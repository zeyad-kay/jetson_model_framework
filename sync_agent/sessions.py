"""Read-only view of the session directories under sessions_dir: each session's state, from its
done markers and how recently its files changed, and its outputs, as the sync agent pushes them.

A session is a directory with session.json (the server writes it when it creates the session).
Times are Unix seconds. Nothing is ever written.
"""

import builtins
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

# Files (and directories) whose changes mean the session is still being recorded or processed.
ACTIVITY_FILES = ("audio/audio.pcm", "video/video.ts", "transcript/segments.json",
                  "extractions/progress.json", "video/progress.json", "video/wounds")
# What each part of a session writes, and its name for people. Each is marked complete by a
# done marker next to it, <path>.done = {"status": "ok", "failed", "abandoned" or "aborted"}
# (common.io.done_marker): the recordings by the server when recording stops (or "aborted" on
# its next start, if it was cut off), and each output by its model service when it is done.
RECORDINGS = {"audio/audio.pcm": "audio recording", "video/video.ts": "video recording"}
OUTPUTS = {  # by the service name session.json lists
    "asr_service": ("transcript/segments.json", "transcription"),
    "llm_extraction_service": ("extractions/extractions", "extraction"),
    "video_service": ("video/wounds", "wound detection"),
}
# Where the extraction service writes the ePCR: <category>.json, medication_administrations.json
# and progress.json (see llm_extraction_service/schema.py).
EXTRACTIONS_DIR = Path("extractions")
# Where a model writes its predicted wound images, inside a session's directory.
WOUNDS_DIR = Path("video") / "wounds"
WOUND_SUFFIXES = (".jpg", ".jpeg", ".png")
BOX_SUFFIX = ".box"  # an image's bounding boxes, written by the video service next to it
# The recordings the server exports when it stops recording, as the download names them. The
# exports are written atomically (common.io), so one that exists is complete.
EXPORTS = {"audio/audio.mp3": "audio.mp3", "video/video.mp4": "video.mp4"}
VIDEO_SECONDS_NAME = re.compile(r"\d+(\.\d+)?")  # the video service's names: 000012.340


def read_json(path: Path) -> Any:
    """The JSON in path; None if it is missing or not JSON (writes are atomic, so never half-written)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def video_seconds(file: Path) -> float | None:
    """The video position in a wound image's name (000012.340.jpg -> 12.34); None if it has none."""
    # Strict: float() would also take "000000_2" (underscores), "inf" or "1e3".
    return float(file.stem) if VIDEO_SECONDS_NAME.fullmatch(file.stem) else None


def marker_status(path: Path) -> str | None:
    """The status in path's done marker ("ok", "failed", ...); None while there is no marker."""
    marker = path.with_name(path.name + ".done")
    if not marker.exists():
        return None
    data = read_json(marker)
    status = data.get("status") if isinstance(data, dict) else None
    return status if isinstance(status, str) else "unknown"


def mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


class Sessions:
    """Read-only access to the session directories under sessions_dir."""

    def __init__(self, sessions_dir: Path, live_window: float):
        self.sessions_dir = sessions_dir
        self.live_window = live_window

    def directory(self, session_id: str) -> Path | None:
        """The session's directory, or None if session_id isn't a session (or tries to leave sessions_dir)."""
        if not session_id or Path(session_id).name != session_id or session_id.startswith("."):
            return None
        path = self.sessions_dir / session_id
        return path if (path / "session.json").is_file() else None

    @staticmethod
    def outputs(path: Path) -> list[tuple[str, str]]:
        """(path, name) of the outputs the session waits for: those of the services its session.json
        lists, or of every service if it lists none."""
        info = read_json(path / "session.json")
        services = info.get("services") if isinstance(info, dict) else None
        if not isinstance(services, list):
            services = list(OUTPUTS)
        return [OUTPUTS[s] for s in OUTPUTS if s in services]

    def summary(self, path: Path) -> dict:
        """The session at a glance:

            state     "recording" until the server marks both recordings complete, then
                      "processing" until every service the session is for marks its output
                      complete, then "done"; "stalled" instead of recording or processing once
                      nothing has changed for live_window seconds (e.g. a service is down)
            live      whether it is recording or processing
            waiting   the names of what isn't marked complete yet ("extraction", ...)
            problems  [{"what", "status"}] for each marker whose status isn't "ok"
            has_epcr  whether the extraction service has taken in its first segment
        """
        times = [t for t in (mtime(path / f) for f in ACTIVITY_FILES) if t is not None]
        started = mtime(path)  # the server creates the directory and its subdirectories when the session starts
        updated = max(times) if times else started
        recordings = [(name, marker_status(path / f)) for f, name in RECORDINGS.items()]
        outputs = [(name, marker_status(path / f)) for f, name in self.outputs(path)]
        waiting = [name for name, status in recordings + outputs if status is None]
        problems = [{"what": name, "status": status} for name, status in recordings + outputs
                    if status not in (None, "ok")]
        if not waiting:
            state = "done"
        elif updated is not None and time.time() - updated > self.live_window:
            state = "stalled"
        else:
            state = "recording" if any(status is None for _, status in recordings) else "processing"
        return {
            "id": path.name,
            "started": started,
            "updated": updated,
            "state": state,
            "live": state in ("recording", "processing"),
            "waiting": waiting,
            "problems": problems,
            "has_epcr": (path / EXTRACTIONS_DIR / "progress.json").is_file(),
        }

    def directories(self, max_age: float = 0) -> list[Path]:
        """The session directories, newest session.json first; with max_age, only those whose
        session.json is at most max_age seconds old."""
        out = []
        try:
            candidates = [p for p in self.sessions_dir.iterdir() if not p.name.startswith(".")]
        except FileNotFoundError:
            return []
        for p in candidates:
            t = mtime(p / "session.json")
            if t is not None and (not max_age or time.time() - t <= max_age):
                out.append((t, p))
        return [p for _, p in sorted(out, key=lambda x: x[0], reverse=True)]

    def list(self) -> builtins.list[dict]:  # builtins: list is a method of this class
        return sorted((self.summary(p) for p in self.directories()), key=lambda s: s["started"] or 0, reverse=True)

    @staticmethod
    def extraction_files(path: Path) -> builtins.list[Path]:  # builtins: list is a method of this class
        """The extraction service's JSON files in the session, by name."""
        try:
            return sorted(f for f in (path / EXTRACTIONS_DIR).iterdir()
                          if f.suffix == ".json" and not f.name.startswith(".") and f.is_file())
        except OSError:
            return []

    def wounds(self, path: Path) -> builtins.list[dict]:
        """The session's wound images, earliest in the video first, each {name, time, seconds, url, boxes}.

        seconds is the video position the video service puts in the name (000012.340.jpg), or None
        for another name; those follow, oldest first. The url changes when the file does, so a
        page never shows a stale cached copy."""
        try:
            files = [f for f in (path / WOUNDS_DIR).iterdir()
                     if f.suffix.lower() in WOUND_SUFFIXES and not f.name.startswith(".") and f.is_file()]
        except OSError:
            return []
        out = []
        for f in files:
            t = mtime(f)
            if t is not None:
                out.append({"name": f.name, "time": t, "seconds": video_seconds(f),
                            "url": self.wound_url(path, f, t), "boxes": self.wound_url(path, f.with_suffix(BOX_SUFFIX))})
        return sorted(out, key=lambda w: (w["seconds"] is None, w["seconds"] or 0, w["time"], w["name"]))

    @staticmethod
    def wound_url(path: Path, file: Path, t: float | None = None) -> str | None:
        """The url of one of the session's wound files, or None if it doesn't exist. The url
        carries the file's modification time t, so it changes when the file does."""
        if t is None:
            t = mtime(file)
            if t is None:
                return None
        return f"/api/sessions/{quote(path.name)}/wounds/{quote(file.name)}?v={int(t * 1000)}"

    @staticmethod
    def wound_file(path: Path, name: str) -> Path | None:
        """A wound image or .box file of the session, or None if name isn't one (or tries to leave the directory)."""
        if Path(name).name != name or name.startswith(".") or not name.lower().endswith(WOUND_SUFFIXES + (BOX_SUFFIX,)):
            return None
        file = path / WOUNDS_DIR / name
        return file if file.is_file() else None

    @staticmethod
    def exports(path: Path) -> builtins.list[tuple[Path, str]]:
        """(file, name in the zip) of the session's exported recordings, once it has stopped
        recording (both recordings marked complete; the server exports them after that).
        Empty before, or if neither was exported."""
        if any(marker_status(path / f) is None for f in RECORDINGS):
            return []
        return [(path / f, name) for f, name in EXPORTS.items() if (path / f).is_file()]

    def detail(self, path: Path) -> tuple[dict, str]:
        """The session's snapshot, as the agent pushes it: its summary with its extractions, wound
        images and download, and an ETag that changes whenever any of them does (not with
        "updated" alone: a growing recording changes nothing the dashboard shows). extractions
        is the extraction service's output as it wrote it, {<file stem>: its JSON}:
        {"vital_signs": [...], "medication_administrations": [...], "progress": {...}, ...}."""
        summary = self.summary(path)
        files = self.extraction_files(path)
        stats = [(f.name, *stat) for f in files if (stat := _stat(f)) is not None]
        wounds = self.wounds(path)
        exports = [name for _, name in self.exports(path)]
        download = {"url": f"/api/sessions/{quote(path.name)}/download", "files": exports} if exports else None
        changes = (tuple(stats), summary["state"], tuple(summary["waiting"]),
                   tuple((p["what"], p["status"]) for p in summary["problems"]),
                   tuple((w["name"], w["time"], w["boxes"]) for w in wounds), tuple(exports))
        # Stable across runs (unlike hash()), so a restarted agent doesn't push everything again.
        etag = '"' + hashlib.sha1(repr(changes).encode()).hexdigest()[:16] + '"'
        extractions = {f.stem: read_json(f) for f in files}
        return {**summary, "extractions": extractions, "wounds": wounds, "download": download}, etag


def _stat(file: Path) -> tuple[int, int] | None:
    try:
        st = file.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size

