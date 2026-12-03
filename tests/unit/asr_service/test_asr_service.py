"""ASRService (asr_service/service.py) with a stand-in model: transcribing audio.pcm until it is
complete, segments.json and its marker, failures, giving up, shutdown, and diarizing."""

import logging
from pathlib import Path
from typing import Any, cast

import pytest

from asr_fakes import read, turn, word_speakers, words
from asr_service.config import Config
from asr_service.model import Nemotron
from asr_service.service import ASRService
from common.io import done_marker, write_done
from common.model import StreamingModel
from conftest import RunService, make_session, wait_until


class FakeNemotron(StreamingModel):
    """Stands in for Nemotron, decoding 1 s chunks that don't overlap: "Patient is stable." at 1 s
    once it has any audio. With diarize, "Hello." by speaker 0, then "Hi." by speaker 1, in the
    first chunk instead, and "turns" in every output. With fail, the predict() after that raises."""

    chunk_seconds = 1.0
    token_seconds = 0.08
    sampling_rate = 16000
    language = "en-US"

    def __init__(self, fail: bool = False, diarize: bool = False) -> None:
        self.fail = fail
        self.diarize = diarize
        self.calls: list[str] = []
        self.received = 0
        self.said = False

    def chunk_span(self, index: int) -> tuple[int, int]:
        size = int(self.chunk_seconds * self.sampling_rate)
        return index * size, (index + 1) * size

    def start(self) -> None:
        self.calls.append("start")
        self.received, self.said = 0, False

    def predict(self, inputs: dict) -> dict[str, Any]:
        if self.said and self.fail:
            raise RuntimeError("model failed")
        self.received += len(inputs["samples"])
        fragments: list[tuple[str, float]] = []
        turns: list[dict[str, Any]] = []
        if self.received and not self.said:
            self.said = True
            if self.diarize:
                fragments, turns = [(" Hello.", 0.1), (" Hi.", 0.6)], [turn(0.0, 0.5, 0), turn(0.5, 1.0, 1)]
            else:
                fragments = [("Patient ", 1.0), ("is stable.", 1.0)]
        if inputs["final"]:
            self.calls.append("final")
        out = {"fragments": fragments, "seconds": self.received / self.sampling_rate}
        if self.diarize:
            out["turns"] = turns
        return out

    def stop(self) -> None:
        self.calls.append("stop")


def make_asr_service(sessions_dir: Path, model: FakeNemotron, abandon_timeout: float = 1800.0,
                     diarize: bool = False) -> ASRService:
    service = ASRService(Config(sessions_dir=str(sessions_dir), poll_interval=0.01, status_path=None,
                                abandon_timeout=abandon_timeout, diarize=diarize))
    service.load_model = lambda: cast(Nemotron, model)  # type: ignore[method-assign]
    service._scan_interval = 0.01
    return service


@pytest.fixture(autouse=True)
def logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="asr_service")


def finished(caplog: pytest.LogCaptureFixture) -> bool:
    return "session s1 finished" in caplog.text


@pytest.fixture
def recorded(tmp_path: Path) -> Path:
    session_dir = make_session(tmp_path, "s1")
    (session_dir / "audio" / "audio.pcm").write_bytes(b"\0" * 32000)  # 1 s: a chunk
    return session_dir


def segment_ids(session_dir: Path) -> list[int]:
    return [s["segment_id"] for s in read(session_dir / "transcript" / "segments.json")]


def test_transcribes_until_audio_pcm_is_complete_and_marks_segments_json(recorded: Path,
                                                                         run_service: RunService,
                                                                         caplog: pytest.LogCaptureFixture) -> None:
    model = FakeNemotron()
    run_service(make_asr_service(recorded.parent, model))
    transcript = recorded / "transcript"

    assert wait_until(lambda: model.said)
    assert segment_ids(recorded) == []  # the segment is still open
    assert not wait_until(lambda: finished(caplog), timeout=0.3)  # still recording
    with (recorded / "audio" / "audio.pcm").open("ab") as f:
        f.write(b"\0" * 3200)  # less than a chunk: handed out once the audio is complete
    assert not wait_until(lambda: model.received > 16000, timeout=0.3)
    write_done(recorded / "audio" / "audio.pcm")  # the server stops recording
    assert wait_until(lambda: finished(caplog))

    assert model.calls == ["start", "final", "stop"]
    assert model.received == 17600  # every sample, once
    assert read(done_marker(transcript / "segments.json")) == {"status": "ok"}
    assert segment_ids(recorded) == [1]  # the last segment, written before the marker
    words = [w["word"] for w in read(transcript / "segments.json")[0]["text"]]
    assert words == ["Patient", "is", "stable."]
    assert not (transcript / "transcript.jsonl").exists()


def test_a_failing_model_marks_segments_json_failed(recorded: Path, run_service: RunService,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    model = FakeNemotron(fail=True)
    run_service(make_asr_service(recorded.parent, model))
    assert wait_until(lambda: model.said)
    with (recorded / "audio" / "audio.pcm").open("ab") as f:
        f.write(b"\0" * 32000)  # the next chunk, whose predict() fails
    assert wait_until(lambda: finished(caplog))
    assert "session s1 failed" in caplog.text
    assert model.calls[-1] == "stop"
    assert read(recorded / "transcript" / "segments.json.done") == {"status": "failed"}
    assert segment_ids(recorded) == [1]  # what was transcribed before the failure


def test_audio_complete_without_being_recorded_ends_at_once(tmp_path: Path, run_service: RunService,
                                                            caplog: pytest.LogCaptureFixture) -> None:
    session = make_session(tmp_path, "s1")
    write_done(session / "audio" / "audio.pcm")  # no stream was ever published
    model = FakeNemotron()
    run_service(make_asr_service(tmp_path, model))
    assert wait_until(lambda: finished(caplog))
    assert model.calls == ["start", "final", "stop"]
    assert read(session / "transcript" / "segments.json.done") == {"status": "ok"}
    assert segment_ids(session) == []


def test_audio_never_marked_complete_is_given_up_on(recorded: Path, run_service: RunService,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    run_service(make_asr_service(recorded.parent, FakeNemotron(), abandon_timeout=0.3))
    assert wait_until(lambda: finished(caplog))
    assert "giving up on session s1" in caplog.text
    assert read(recorded / "transcript" / "segments.json.done") == {"status": "abandoned"}
    assert segment_ids(recorded) == [1]


def test_shutdown_before_the_audio_is_complete_leaves_the_session_to_resume(recorded: Path,
                                                                            run_service: RunService,
                                                                            caplog: pytest.LogCaptureFixture) -> None:
    model = FakeNemotron()
    runner = run_service(make_asr_service(recorded.parent, model))
    assert wait_until(lambda: model.said)
    runner.stop()
    assert finished(caplog) and "interrupted by shutdown" in caplog.text
    assert model.calls == ["start", "stop"]
    assert segment_ids(recorded) == [1]  # the audio so far was transcribed
    assert not (recorded / "transcript" / "segments.json.done").exists()


@pytest.mark.parametrize("diarize", [False, True])
def test_an_unfinished_session_carries_on_from_the_end_of_its_last_segment(recorded: Path,
                                                                           run_service: RunService,
                                                                           caplog: pytest.LogCaptureFixture,
                                                                           diarize: bool) -> None:
    first = FakeNemotron(diarize=diarize)
    runner = run_service(make_asr_service(recorded.parent, first, diarize=diarize))
    assert wait_until(lambda: first.said)
    runner.stop()  # or a crash: either way, segments.json isn't marked complete
    [before] = read(recorded / "transcript" / "segments.json")
    end = before["end"]  # 1.0, or 0.68 with diarize ("Hi." from 0.6, a token long)

    with (recorded / "audio" / "audio.pcm").open("ab") as f:
        f.write(b"\0" * 32000)  # 1 s more recorded meanwhile
    write_done(recorded / "audio" / "audio.pcm")
    second = FakeNemotron(diarize=diarize)
    run_service(make_asr_service(recorded.parent, second, diarize=diarize))
    assert wait_until(lambda: done_marker(recorded / "transcript" / "segments.json").exists())
    assert read(recorded / "transcript" / "segments.json.done") == {"status": "ok"}
    assert f"resuming after segment 1, from {end:.3f}s" in caplog.text
    assert second.received == 32000 - round(end * 16000)  # only the audio from there
    segments = read(recorded / "transcript" / "segments.json")
    assert segments[0] == before
    [after] = segments[1:]
    assert after["segment_id"] == 2
    if diarize:  # the model's times, shifted by where it started
        assert [(w["word"], w["start"], w["speaker"]) for w in after["text"]] == [
            ("Hello.", round(end + 0.1, 3), 0), ("Hi.", round(end + 0.6, 3), 1)]
    else:
        assert (after["start"], after["end"], words(after)) == (end, end + 1.0, "Patient is stable.")


def test_sessions_already_transcribed_are_skipped(recorded: Path, run_service: RunService,
                                                  caplog: pytest.LogCaptureFixture) -> None:
    write_done(recorded / "transcript" / "segments.json")
    model = FakeNemotron()
    run_service(make_asr_service(recorded.parent, model))
    assert wait_until(lambda: "waiting for a session" in caplog.text)
    assert not wait_until(lambda: "session s1 started" in caplog.text, timeout=0.2)
    assert model.calls == []


def test_diarizing_writes_each_words_speaker(recorded: Path, run_service: RunService,
                                             caplog: pytest.LogCaptureFixture) -> None:
    run_service(make_asr_service(recorded.parent, FakeNemotron(diarize=True), diarize=True))
    write_done(recorded / "audio" / "audio.pcm")
    assert wait_until(lambda: finished(caplog))
    segments = read(recorded / "transcript" / "segments.json")
    # both turns in one segment: it is shorter than ASR_SEGMENT_MIN_LENGTH
    assert [(s["segment_id"], word_speakers(s), words(s)) for s in segments] == [(1, [0, 1], "Hello. Hi.")]
    assert read(recorded / "transcript" / "segments.json.done") == {"status": "ok"}
