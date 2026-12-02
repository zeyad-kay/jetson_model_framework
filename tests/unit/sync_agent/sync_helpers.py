"""Sessions as the sync agent sees them, for its tests: the services, recordings and outputs a
session has, and markers and file ages to set its state with."""

import json
import os
import time
from pathlib import Path


SERVICES = ("asr_service", "llm_extraction_service", "video_service")

RECORDINGS = ("audio/audio.pcm", "video/video.ts")

OUTPUTS = ("transcript/segments.json", "extractions/extractions", "video/wounds")


def mark(session: Path, rel: str, status: str = "ok") -> None:
    (session / f"{rel}.done").write_text(json.dumps({"status": status}))


def touch(session: Path, rel: str, age: float = 0.0) -> None:
    path = session / rel
    path.touch()
    then = time.time() - age
    os.utime(path, (then, then))


def age_everything(session: Path, seconds: float) -> None:
    """Makes every file and directory of the session look `seconds` old."""
    then = time.time() - seconds
    for path in [session, *session.rglob("*")]:
        os.utime(path, (then, then))
