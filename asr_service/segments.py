import bisect
import json
import os
import re
from pathlib import Path
from typing import Any, Optional, Union

# A word that ends a sentence: ends in . ! or ?, maybe followed by closing quotes or brackets.
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")
# Words ending in a period that don't end a sentence.
_ABBREVIATIONS = {"dr.", "mr.", "mrs.", "ms.", "st.", "vs.", "e.g.", "i.e.", "approx.", "no."}


class SegmentTracker:
    """Groups timestamped transcript fragments into segments of words, live.

    A segment ends either
      - at the end of a sentence (a word ending in . ! or ?), once the segment
        holds at least min_length seconds of audio, or
      - at a pause of at least min_pause seconds of audio with no text.
    The end of a sentence is only known once the next whitespace arrives (a
    fragment like "3." may go on as "3.5"), so the segment closes then. Because
    silence produces no fragments, tick() is how the tracker learns the audio
    position advanced and closes the segment without waiting for the next
    fragment.

    Only closed segments are written to the JSON file, as a list of
    {"segment_id": n, "start", "end", "text": [{"word", "start", "end"}]},
    with segment_id counting up from 1. The segment still growing is held back
    until it closes. The file is replaced atomically, so readers never see a
    partial write, and it is rewritten only when a segment closes.

    segments carries on a transcript an earlier run wrote (the file's closed
    segments, which it keeps, numbering the new ones after them); start is where
    the audio fed from now on begins, in seconds (the fragments' stamps are at
    least that).

    Word times are estimates. Fragments arrive stamped with the end of the
    audio chunk (chunk_seconds long) they were decoded from, so every fragment
    of a chunk shares one stamp. Once a chunk is complete its span is divided
    evenly between its fragments, and a word runs from the start of its first
    fragment to the end of its last. A segment runs from its first word's start
    to its last word's end. Pauses are still judged on the raw stamps.
    Not thread-safe: the ASR service calls it only from its session loop (save() and
    finalize_outputs()).
    """

    def __init__(self, path: Union[str, Path], min_pause: float, min_length: float, chunk_seconds: float,
                 segments: Optional[list[dict]] = None, start: float = 0.0):
        self.path = Path(path)
        self.min_pause = min_pause
        self.min_length = min_length
        self.chunk_seconds = chunk_seconds
        self._segments = list(segments or [])
        self._start = start  # where the audio begins
        self._open = False  # whether the last segment (not written yet) can still grow
        self._last_t = start  # stamp of the last chunk added to the open segment
        self._word: Optional[dict] = None  # the word still being built, in the open segment
        self._boundary = True  # whitespace was seen, so the next text starts a new word
        self._chunk_t = start  # fragments of the chunk still being received
        self._chunk_fragments: list[str] = []
        self._dirty = True  # write an initial empty file
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.flush()

    def add(self, text: str, t: float) -> None:
        if self._chunk_fragments and t != self._chunk_t:
            self._flush_chunk()
        self._chunk_t = t
        self._chunk_fragments.append(text)

    def tick(self, t: float) -> None:
        """Reports the audio position; closes the open segment if the pause is long enough."""
        if self._chunk_fragments and t > self._chunk_t:
            self._flush_chunk()  # the audio moved on, so that chunk is complete
        if not self._chunk_fragments and self._open and t - self._last_t >= self.min_pause:
            self._close_open()
        self._write_if_dirty()

    def close(self) -> None:
        """Ends the open segment (the session is over) and writes the file."""
        self._flush_chunk()
        self._close_open()
        self._write_if_dirty()

    def flush(self) -> None:
        self._write_if_dirty()

    def __len__(self) -> int:
        """Number of segments written (closed)."""
        return len(self._segments) - self._open

    def _flush_chunk(self) -> None:
        """Turns the received chunk's fragments into words, spreading them over the chunk's span."""
        fragments, t = self._chunk_fragments, self._chunk_t
        self._chunk_fragments = []
        if not fragments:
            return
        if self._open and t - self._last_t >= self.min_pause:
            self._close_open()
        start = max(t - self.chunk_seconds, self._start)
        step = (t - start) / len(fragments)
        for i, fragment in enumerate(fragments):
            for piece in re.findall(r"\s+|\S+", fragment):
                self._feed(piece, start + i * step, start + (i + 1) * step)
        if self._open:
            self._last_t = t

    def _feed(self, piece: str, start: float, end: float) -> None:
        if piece.isspace():
            self._boundary = True
            if self._ends_long_sentence():
                self._close_open()
            return
        if self._word is not None and not self._boundary:
            self._word["word"] += piece
            self._word["end"] = end
        else:
            if not self._open:
                self._segments.append(
                    {"segment_id": len(self._segments) + 1, "start": start, "end": end, "text": []}
                )
                self._open = True
            self._word = {"word": piece, "start": start, "end": end}
            self._segments[-1]["text"].append(self._word)
            self._boundary = False
        self._segments[-1]["end"] = end

    def _ends_long_sentence(self) -> bool:
        """Whether the open segment's last word ends a sentence, and the segment is min_length long."""
        w = self._word
        if not self._open or w is None:
            return False
        word = w["word"].lower()
        return (bool(_SENTENCE_END.search(word)) and word not in _ABBREVIATIONS
                and w["end"] - self._segments[-1]["start"] >= self.min_length)

    def _close_open(self) -> None:
        if self._open:
            self._open = False
            self._word = None
            self._boundary = True
            self._dirty = True

    def _write_if_dirty(self) -> None:
        if not self._dirty:
            return
        closed = self._segments[:-1] if self._open else self._segments
        out = [
            {
                "segment_id": s["segment_id"],
                "start": round(s["start"], 3),
                "end": round(s["end"], 3),
                "text": [
                    {"word": w["word"], "start": round(w["start"], 3), "end": round(w["end"], 3)}
                    for w in s["text"]
                ],
            }
            for s in closed
        ]
        _write_json(self.path, out)
        self._dirty = False


def _write_json(path: Path, value: Any) -> None:
    """Replaces path's contents atomically, so readers never see a partial write."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class SpeakerSegmentTracker:
    """Groups timestamped transcript fragments into segments of whole speaker turns, live.

        tracker.add(text, t)        a fragment, stamped with when its first token was said
        tracker.add_turns(turns)    the diarizer's timeline (see Nemotron)
        tracker.tick(t)             places the words the timeline now covers
        tracker.close()             places the rest, ends the open segment, writes the file

    A word runs from its first fragment's stamp to token_seconds after its last one's (the
    fragments' resolution). The turns are runs of {"start", "end", "speaker"}, speaker None
    where no one talks, each starting where the one before ended. A word goes to the speaker
    who talks the longest from margin seconds before its first token to that token's end, or
    if no one does, to the speaker who talks nearest to it: the decoder emits tokens a little
    after they are said, the more so for a word's later tokens (its closing punctuation only
    once the next word starts), so a word's start is the best clue to who said it. It is
    placed once the turns reach that far.

    A segment holds as many speakers' turns as it takes to reach min_length seconds of
    audio, and then ends with the turn that reaches it: a placed word joins the open segment
    unless
      - its speaker is not the last word's, and the segment already holds min_length seconds
        (from its first word's start to its last word's end): that turn is over; or
      - it comes min_pause seconds or more after the segment's last word;
    then that segment closes and the word opens the next one. A segment also closes once the
    turns reach min_pause seconds past both its last word and the last speech (a pause), and
    at close(). A single speaker's turn, however long, is not split but at a pause.

    Only closed segments are written to the JSON file, as a list of
    {"segment_id": n, "start", "end", "text": [{"word", "start", "end", "speaker"}]}, with
    segment_id counting up from 1 and speaker the diarizer's number (None if no one was
    heard yet). The file is replaced atomically, and rewritten only when a segment closes.

    segments carries on a transcript an earlier run wrote (the file's closed segments, which
    it keeps, numbering the new ones after them); start is where the audio fed from now on
    begins, in seconds (the fragments' stamps and the turns are at least that).
    Not thread-safe: the ASR service calls it only from its session loop (save() and
    finalize_outputs()).
    """

    def __init__(self, path: Union[str, Path], min_pause: float, min_length: float, token_seconds: float,
                 margin: float = 0.24, segments: Optional[list[dict]] = None, start: float = 0.0):
        self.path = Path(path)
        self.min_pause = min_pause
        self.min_length = min_length
        self.token_seconds = token_seconds
        self.margin = margin
        # {"segment_id", "words"}, each word with its "speaker"
        self._segments = [{"segment_id": s["segment_id"], "words": list(s["text"])} for s in segments or []]
        self._open = False  # whether the last segment (not written yet) can still grow
        self._pending: list[dict] = []  # words not placed in a segment yet, in order
        self._word: Optional[dict] = None  # the last word, which can still grow
        self._boundary = True  # whitespace was seen, so the next text starts a new word
        self._turns: list[list] = []  # [start, end, speaker]
        self._turn_starts: list[float] = []
        self._covered = start  # how far the turns reach
        self._last_speech = start  # where the last speech in them ends
        self._dirty = True  # write an initial empty file
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.flush()

    def add(self, text: str, t: float) -> None:
        for piece in re.findall(r"\s+|\S+", text):
            if piece.isspace():
                self._boundary = True
            elif self._word is not None and not self._boundary:
                self._word["word"] += piece
                self._word["end"] = max(self._word["end"], t + self.token_seconds)
            else:
                self._word = {"word": piece, "start": t, "end": t + self.token_seconds}
                self._pending.append(self._word)
                self._boundary = False

    def add_turns(self, turns: list[dict]) -> None:
        for turn in turns:
            start, end, speaker = turn["start"], turn["end"], turn["speaker"]
            last = self._turns[-1] if self._turns else None
            if last is not None and last[2] == speaker and last[1] == start:
                last[1] = end
            else:
                self._turns.append([start, end, speaker])
                self._turn_starts.append(start)
            self._covered = max(self._covered, end)
            if speaker is not None:
                self._last_speech = max(self._last_speech, end)

    def tick(self, t: float) -> None:
        """Places the words the turns now cover, and closes the open segment at a pause."""
        self._advance(force=False)
        self._write_if_dirty()

    def close(self) -> None:
        """Places the rest of the words (the session is over), ends the open segment and writes the file."""
        self._advance(force=True)
        self._close_open()
        self._write_if_dirty()

    def flush(self) -> None:
        self._write_if_dirty()

    def __len__(self) -> int:
        """Number of segments written (closed)."""
        return len(self._segments) - self._open

    def _advance(self, force: bool) -> None:
        while self._pending and (force or self._pending[0]["start"] + self.token_seconds <= self._covered):
            word = self._pending.pop(0)
            self._place(word, self._speaker_of(word))
        if (self._open and not self._pending
                and max(self._last_word()["end"], self._last_speech) + self.min_pause <= self._covered):
            self._close_open()

    def _place(self, word: dict, speaker: Optional[int]) -> None:
        word["speaker"] = speaker
        if self._open:
            words = self._segments[-1]["words"]
            last = words[-1]
            turn_over = speaker != last["speaker"] and last["end"] - words[0]["start"] >= self.min_length
            if turn_over or word["start"] - last["end"] >= self.min_pause:
                self._close_open()
        if not self._open:
            self._segments.append({"segment_id": len(self._segments) + 1, "words": []})
            self._open = True
        self._segments[-1]["words"].append(word)

    def _last_word(self) -> dict:
        return self._segments[-1]["words"][-1]

    def _speaker_of(self, word: dict) -> Optional[int]:
        """The speaker who talks the longest around the word's start, else the nearest one."""
        lo, hi = word["start"] - self.margin, word["start"] + self.token_seconds
        i = max(bisect.bisect_right(self._turn_starts, lo) - 1, 0)
        talk: dict[int, float] = {}
        j = i
        while j < len(self._turns) and self._turns[j][0] < hi:
            start, end, speaker = self._turns[j]
            overlap = min(end, hi) - max(start, lo)
            if speaker is not None and overlap > 0:
                talk[speaker] = talk.get(speaker, 0.0) + overlap
            j += 1
        if talk:
            return max(talk, key=lambda speaker: talk[speaker])
        before = next((t for t in reversed(self._turns[: i + 1]) if t[2] is not None and t[1] <= lo), None)
        after = next((t for t in self._turns[j:] if t[2] is not None), None)
        if before is None or after is None:
            return (before or after or (None, None, None))[2]
        return before[2] if lo - before[1] <= after[0] - hi else after[2]

    def _close_open(self) -> None:
        if self._open:
            self._open = False
            self._dirty = True
            if self._word is self._last_word():
                self._boundary = True  # a written word doesn't grow: more text starts a new one

    def _write_if_dirty(self) -> None:
        if not self._dirty:
            return
        closed = self._segments[:-1] if self._open else self._segments
        out = [
            {
                "segment_id": s["segment_id"],
                "start": round(s["words"][0]["start"], 3),
                "end": round(s["words"][-1]["end"], 3),
                "text": [
                    {"word": w["word"], "start": round(w["start"], 3), "end": round(w["end"], 3),
                     "speaker": w["speaker"]}
                    for w in s["words"]
                ],
            }
            for s in closed
        ]
        _write_json(self.path, out)
        self._dirty = False
