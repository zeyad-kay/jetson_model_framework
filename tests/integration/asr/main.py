"""Integration test for the ASR service (asr_service), on its own.

Creates a session for the ASR service, then writes asr/inputs/audio.pcm (16-bit mono PCM at
--sampling-rate) into <session>/audio/audio.pcm as the server does during a session: appended in
real time, a burst of --burst-seconds of audio at a time, as each upload arrives and is decoded.
When all of it is written it marks it complete (audio.pcm.done), waits for the service to mark
its transcript complete (segments.json.done, which must say {"status": "ok"}), and checks the
transcript: segments.json. Against the ground truth in
asr/ground_truth/segments.json: segments.json must have the same number of segments, each
starting and ending within --segment-tolerance seconds of the reference. Word timestamps aren't
compared. The transcript's word error rate (WER) against the reference's words is reported, for
the whole transcript and segment by segment, but never fails the test.

    docker compose run --rm asr_test
    docker compose run --rm asr_test --audio-file /tests/integration/asr/inputs/clip.pcm   # no ground truth checks
    python tests/integration/asr/main.py --dry-run

The input (kept out of git) is what the ASR reads in production: audio encoded as the phone app
encodes it (AAC), then decoded by the server's decoder command (server/converters.py,
AudioDecoder.decoder_cmd; keep them the same). It is server/ground_truth/audio.pcm, which the
server's integration test checks the server makes. To make it from any audio (run in the tests
image, which has the server's ffmpeg):

    ffmpeg -i <audio> -vn -ac 1 -ar 16000 -c:a aac -b:a 96k -f adts /tmp/audio.aac
    ffmpeg -loglevel error -f aac -i pipe:0 -vn -f s16le -ac 1 -ar 16000 -flush_packets 1 pipe:1 \
        < /tmp/audio.aac > asr/inputs/audio.pcm

Exits non-zero if any check fails. See harness.py for how it runs.
"""

import argparse
import functools
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tests/integration, for harness.py
import harness  # noqa: E402
from testlog import fail, log  # noqa: E402

AUDIO = HERE / "inputs" / "audio.pcm"
GROUND_TRUTH = HERE / "ground_truth"  # segments.json for AUDIO


def normalize(text: str) -> list[str]:
    """Words for scoring: lowercased, hyphens and dashes as spaces, other punctuation dropped.

    Apostrophes stay inside words, so "we've" and "we have" still differ.
    """
    text = re.sub(r"[-\u2010-\u2015]", " ", text.lower().replace("\u2019", "'"))
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def wer(reference: list[str], hypothesis: list[str]) -> tuple[float, int, int, int]:
    """Word error rate of hypothesis against reference, with its (substitutions, deletions, insertions).

    Levenshtein alignment over words; WER = (S + D + I) / len(reference).
    """
    # Each cell holds (cost, S, D, I) for the best alignment of the prefixes.
    prev = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref_word in enumerate(reference, 1):
        cur = [(i, 0, i, 0)]
        for j, hyp_word in enumerate(hypothesis, 1):
            if ref_word == hyp_word:
                best = prev[j - 1]
            else:
                c, s, d, n = prev[j - 1]
                best = (c + 1, s + 1, d, n)
            c, s, d, n = prev[j]
            if c + 1 < best[0]:
                best = (c + 1, s, d + 1, n)
            c, s, d, n = cur[j - 1]
            if c + 1 < best[0]:
                best = (c + 1, s, d, n + 1)
            cur.append(best)
        prev = cur
    cost, s, d, n = prev[-1]
    return cost / max(len(reference), 1), s, d, n


def pcm_feed(source: Path, sampling_rate: int, burst_seconds: float) -> tuple[harness.Feed, str]:
    """A feed that appends `source` (16-bit mono PCM) to <session>/audio/audio.pcm in real time, as
    the server's decoder does during a session: each burst of burst_seconds of audio written once
    that much time has passed since the start (as an upload of it would arrive), then marks it
    complete (audio.pcm.done); and its dry-run description."""
    burst = max(1, round(burst_seconds * sampling_rate)) * 2  # whole samples

    def feed(session_dir: Path) -> tuple[bool, str]:
        data = source.read_bytes()
        output = session_dir / "audio" / "audio.pcm"
        log.info("writing %s to %s: %d bytes (%.2fs), %gs at a time in real time",
                 source, output, len(data), len(data) / (2 * sampling_rate), burst_seconds)
        start = time.monotonic()
        with open(output, "ab") as out:
            for offset in range(0, len(data), burst):
                piece = data[offset:offset + burst]
                due = start + (offset + len(piece)) / (2 * sampling_rate)
                time.sleep(max(0.0, due - time.monotonic()))
                out.write(piece)
                out.flush()
        harness.write_done(output)
        return True, f"wrote audio/audio.pcm in real time ({len(data)} bytes, {len(data) / (2 * sampling_rate):.2f}s)"

    return feed, (f"append {source} to <session>/audio/audio.pcm, {burst} bytes ({burst_seconds:g}s) at a time "
                  f"in real time, then write <session>/audio/audio.pcm.done")


def segments_text(segments: list[dict]) -> str:
    """The transcript of a segments.json: its segments' words, in order."""
    return " ".join(str(w.get("word") or "") for s in segments for w in s.get("text") or [])


def compare_segments(segments: list[dict], reference: list[dict], tolerance: float, checks: harness.Checks) -> None:
    """Same number of segments as the reference, each with its start and end within `tolerance` seconds."""
    if not checks.check(len(segments) == len(reference),
                        f"{len(segments)} segment(s), reference has {len(reference)}"):
        return
    for seg, ref in zip(segments, reference):
        d_start = abs(seg["start"] - ref["start"])
        d_end = abs(seg["end"] - ref["end"])
        checks.check(d_start <= tolerance and d_end <= tolerance,
                     f"segment {ref['segment_id']}: {seg['start']:.2f}-{seg['end']:.2f}s vs reference "
                     f"{ref['start']:.2f}-{ref['end']:.2f}s (off by {d_start:.2f}s / {d_end:.2f}s, "
                     f"tolerance {tolerance:g}s)")


def describe_wer(reference: list[str], hypothesis: list[str]) -> str:
    rate, s, d, n = wer(reference, hypothesis)
    return f"{rate:.1%} ({len(reference)} words: {s} substituted, {d} deleted, {n} inserted)"


def report_wer(segments: list[dict], reference_segments: list[dict], text: str) -> None:
    """Logs the transcript's word error rate against the reference: a report, never a failure.
    Segment by segment too, when the segments pair up with the reference's (same count, ids in
    order), which shows where the errors are (around a restart, say)."""
    log.info("word error rate: %s", describe_wer(normalize(segments_text(reference_segments)), normalize(text)))
    if len(segments) == len(reference_segments):
        for seg, ref in zip(segments, reference_segments):
            log.info("  segment %s: %s", ref.get("segment_id"),
                     describe_wer(normalize(segments_text([ref])), normalize(segments_text([seg]))))


def verify(session_dir: Path, session_id: str, checks: harness.Checks, ground_truth: Path | None,
           segment_tolerance: float) -> None:
    transcript_dir = session_dir / "transcript"

    segments_path = transcript_dir / "segments.json"
    segments: Any = None  # the JSON in segments.json, if it is there
    segments_ok = False
    text = ""
    if segments_path.is_file():
        segments = json.loads(segments_path.read_text(encoding="utf-8"))
    if checks.check(isinstance(segments, list) and bool(segments),
                    f"segments.json has segments ({len(segments) if isinstance(segments, list) else 'missing'})"):
        ids = [s.get("segment_id") for s in segments]
        segments_ok = checks.check(ids == list(range(1, len(ids) + 1)), f"segment ids run 1..{len(ids)}")
        # Each from where the last ended, or later: a resumed run starts at the last segment's end.
        overlaps = [f"{a.get('segment_id')} ends at {a.get('end')}, {b.get('segment_id')} starts at {b.get('start')}"
                    for a, b in zip(segments, segments[1:]) if b.get("start", 0) < a.get("end", 0) - 0.001]
        checks.check(not overlaps, f"the segments follow one another in time ({len(overlaps)} overlap: {overlaps[:3]})")
        checks.check(all(s.get("text") for s in segments), "every segment has words")
        text = segments_text(segments)
    checks.check(bool(text), f"the transcript has text ({len(text.split())} words)")

    if ground_truth is not None:
        log.info("against the ground truth in %s:", ground_truth)
        reference_segments = json.loads((ground_truth / "segments.json").read_text(encoding="utf-8"))
        if segments_ok:
            compare_segments(segments, reference_segments, segment_tolerance, checks)
        if text:
            report_wer(segments if segments_ok else [], reference_segments, text)

    if text:
        log.info("transcript (first 300 chars):\n  %s", text[:300])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-file", type=Path, default=AUDIO,
                        help=f"16-bit mono PCM at --sampling-rate, as the server decodes it (default: {AUDIO})")
    parser.add_argument("--sampling-rate", type=int, default=16000,
                        help="PCM sample rate; must match the ASR's SAMPLING_RATE (default: 16000)")
    parser.add_argument("--burst-seconds", type=float, default=2.0,
                        help="seconds of audio written at a time, as each upload arrives at the server: "
                             "the phone app's upload interval (default: 2)")
    parser.add_argument("--ground-truth", type=Path,
                        help=f"directory with the reference segments.json (default: "
                             f"{GROUND_TRUTH} for the default audio; none for another --audio-file, "
                             "which skips the ground truth checks)")
    parser.add_argument("--segment-tolerance", type=float, default=5.0,
                        help="seconds each segment's start and end may differ from the reference (default: 5)")
    harness.add_common_args(parser, service="asr_service", log_name="asr", ffmpeg=False)
    args = parser.parse_args()
    harness.setup_log("asr_service", args)

    audio = harness.require_file(args.audio_file)
    if audio.stat().st_size == 0 or audio.stat().st_size % 2:
        fail(f"{audio} isn't 16-bit PCM: {audio.stat().st_size} bytes")
    if args.burst_seconds <= 0:
        fail("--burst-seconds must be more than 0")
    ground_truth = args.ground_truth
    if ground_truth is None and audio.resolve() == AUDIO:
        ground_truth = GROUND_TRUTH
    if ground_truth is not None:
        harness.require_file(ground_truth / "segments.json")
    else:
        log.info("no ground truth for this audio; skipping the segment checks and the WER report")
    verify_fn = functools.partial(verify, ground_truth=ground_truth,
                                  segment_tolerance=args.segment_tolerance)
    feed, dry_run = pcm_feed(audio, args.sampling_rate, args.burst_seconds)
    harness.run("asr_service", args, feed, dry_run, verify_fn, "audio/audio.pcm", "transcript/segments.json")


if __name__ == "__main__":
    main()
