"""What the dashboard holds of each session, as the Jetson's sync agent pushes it (sync_agent/),
in data_dir:

    <data_dir>/<session_id>/snapshot.json     {"etag", "received", "snapshot"}: the session's
                                              latest snapshot (sync_agent/sessions.py,
                                              Sessions.detail), its ETag there, and when it came
    <data_dir>/<session_id>/wounds/<name>     its wound images and .box files, each with the
                                              modification time it had on the device
    <data_dir>/<session_id>/exports/<name>    its exported recordings (audio.mp3, video.mp4),
                                              once whole; <name>.part while they come in, with
                                              <name>.size, the size they will have

The device is heard from at each request it makes (heartbeat()); a session it last said was
recording or processing shows as "offline" once it hasn't been heard from for offline_after
seconds (no coverage, powered off).
"""

import builtins
import json
import os
import threading
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

from common.io import write_json, write_text

WOUND_SUFFIXES = (".jpg", ".jpeg", ".png")
BOX_SUFFIX = ".box"
EXPORT_NAMES = ("audio.mp3", "video.mp4")  # in the order the download lists them
LIVE_STATES = ("recording", "processing")


def valid_name(name: str) -> bool:
    """A session id or file name that stays in its directory."""
    return bool(name) and Path(name).name == name and not name.startswith(".") and "\\" not in name


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class UploadMismatch(Exception):
    """An export's piece isn't the next one: the store holds `received` bytes of it."""

    def __init__(self, received: int):
        super().__init__(received)
        self.received = received


class Store:
    def __init__(self, data_dir: Path, offline_after: float):
        self.data_dir = data_dir
        self.offline_after = offline_after
        self.last_seen: float | None = None  # when the device was last heard from (this run)
        self._lock = threading.Lock()  # one export piece at a time

    # ── the device's side ──────────────────────────────────────────────────

    def heard_from_device(self) -> None:
        self.last_seen = time.time()

    def etags(self) -> dict[str, str]:
        """The snapshot ETag held of each session."""
        out = {}
        for d in self._session_dirs():
            held = read_json(d / "snapshot.json")
            if isinstance(held, dict) and isinstance(held.get("etag"), str):
                out[d.name] = held["etag"]
        return out

    def holdings(self, session_id: str) -> dict[str, Any]:
        """What is held of the session, for the device to send only the rest."""
        d = self.data_dir / session_id
        held = read_json(d / "snapshot.json")
        return {
            "etag": held.get("etag") if isinstance(held, dict) else None,
            "wounds": {f.name: f.stat().st_mtime_ns // 1_000_000 for f in self._wound_files(d)},
            "exports": {name: status for name in EXPORT_NAMES
                        if (status := self.export_status(session_id, name))["size"] is not None},
        }

    def put_snapshot(self, session_id: str, etag: str, snapshot: dict) -> None:
        write_json(self.data_dir / session_id / "snapshot.json",
                   {"etag": etag, "received": time.time(), "snapshot": snapshot})

    def put_wound(self, session_id: str, name: str, data: bytes, time_ms: int) -> None:
        file = self.data_dir / session_id / "wounds" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_name(f".{name}.tmp")
        tmp.write_bytes(data)
        ns = time_ms * 1_000_000
        os.utime(tmp, ns=(ns, ns))  # its time on the device: the urls and holdings carry it
        os.replace(tmp, file)

    def export_status(self, session_id: str, name: str) -> dict[str, Any]:
        """{"received", "size", "complete"} of an export: size None until its first piece."""
        d = self.data_dir / session_id / "exports"
        whole = d / name
        if whole.is_file():
            size = whole.stat().st_size
            return {"received": size, "size": size, "complete": True}
        try:
            size = int((d / f"{name}.size").read_text())
            received = (d / f"{name}.part").stat().st_size
        except (OSError, ValueError):
            return {"received": 0, "size": None, "complete": False}
        return {"received": received, "size": size, "complete": False}

    def put_export(self, session_id: str, name: str, offset: int, size: int, data: bytes) -> dict[str, Any]:
        """Takes data as the bytes at offset of an export of size bytes, if they are the next
        ones it needs (else raises UploadMismatch). Starting over at offset 0, or with another
        size, drops what it held. Returns export_status() after."""
        d = self.data_dir / session_id / "exports"
        part, size_file = d / f"{name}.part", d / f"{name}.size"
        with self._lock:
            status = self.export_status(session_id, name)
            if offset == 0 or status["size"] != size:
                if offset != 0:
                    raise UploadMismatch(0)
                d.mkdir(parents=True, exist_ok=True)
                (d / name).unlink(missing_ok=True)
                part.write_bytes(b"")
                write_text(size_file, str(size))
                status = {"received": 0, "size": size, "complete": False}
            elif status["complete"] or offset != status["received"]:
                raise UploadMismatch(status["received"])
            if offset + len(data) > size:
                raise ValueError(f"{len(data)} bytes at {offset} run past the size, {size}")
            with open(part, "ab") as f:
                f.write(data)
            if offset + len(data) == size:
                os.replace(part, d / name)
                size_file.unlink(missing_ok=True)
            return self.export_status(session_id, name)

    # ── the page's side ────────────────────────────────────────────────────

    def directory(self, session_id: str) -> Path | None:
        """The session's directory, once it has a snapshot."""
        if not valid_name(session_id):
            return None
        d = self.data_dir / session_id
        return d if (d / "snapshot.json").is_file() else None

    def snapshot(self, d: Path) -> tuple[dict, str]:
        held = read_json(d / "snapshot.json")
        if not isinstance(held, dict) or not isinstance(held.get("snapshot"), dict):
            return {"id": d.name}, ""
        return held["snapshot"], str(held.get("etag") or "")

    def summary(self, d: Path) -> dict:
        """The session at a glance, as the device last said (sync_agent/sessions.py,
        Sessions.summary), but "offline" in place of recording or processing once the device
        hasn't been heard from for offline_after seconds. live is whether it was recording or
        processing when last heard from."""
        snapshot, _ = self.snapshot(d)
        state = snapshot.get("state")
        if state in LIVE_STATES and (self.last_seen is None or time.time() - self.last_seen > self.offline_after):
            state = "offline"
        return {
            "id": d.name,
            "started": snapshot.get("started"),
            "updated": snapshot.get("updated"),
            "state": state,
            "live": snapshot.get("state") in LIVE_STATES,
            "waiting": snapshot.get("waiting") or [],
            "problems": snapshot.get("problems") or [],
            "has_epcr": bool(snapshot.get("has_epcr")),
        }

    def list(self) -> builtins.list[dict]:  # builtins: list is a method of this class
        summaries = [self.summary(d) for d in self._session_dirs() if (d / "snapshot.json").is_file()]
        return sorted(summaries, key=lambda s: s["started"] or 0, reverse=True)

    def detail(self, d: Path) -> tuple[dict, dict, str]:
        """The session's summary, its extractions as the device sent them, and an ETag; the
        summary with "wounds" (those held) and "download" (the exports held whole, or None)."""
        snapshot, etag = self.snapshot(d)
        summary = self.summary(d)
        held = {f.name for f in self._wound_files(d)}
        wounds = []
        for w in snapshot.get("wounds") or []:
            if not isinstance(w, dict) or w.get("name") not in held:
                continue
            box = Path(w["name"]).stem + BOX_SUFFIX
            wounds.append({**w, "url": self.wound_url(d, w["name"]),
                           "boxes": self.wound_url(d, box) if box in held else None})
        exports = self.exports(d)
        download = {"url": f"/api/sessions/{quote(d.name)}/download", "files": [n for _, n in exports]} if exports else None
        summary.pop("has_epcr")
        tag = f'"{hash((etag, summary["state"], tuple(w["url"] for w in wounds), tuple(n for _, n in exports))) & 0xFFFFFFFFFFFF:x}"'
        return {**summary, "wounds": wounds, "download": download}, snapshot.get("extractions") or {}, tag

    def wound_url(self, d: Path, name: str) -> str | None:
        """The url of a wound file held, carrying its time, so it changes when the file does."""
        try:
            t = (d / "wounds" / name).stat().st_mtime_ns // 1_000_000
        except OSError:
            return None
        return f"/api/sessions/{quote(d.name)}/wounds/{quote(name)}?v={t}"

    def wound_file(self, d: Path, name: str) -> Path | None:
        if not valid_name(name) or not name.lower().endswith(WOUND_SUFFIXES + (BOX_SUFFIX,)):
            return None
        file = d / "wounds" / name
        return file if file.is_file() else None

    def exports(self, d: Path) -> builtins.list[tuple[Path, str]]:
        """(file, name in the zip) of the session's recordings held whole."""
        return [(d / "exports" / n, n) for n in EXPORT_NAMES if (d / "exports" / n).is_file()]

    def _session_dirs(self) -> builtins.list[Path]:
        try:
            return [d for d in self.data_dir.iterdir() if d.is_dir() and valid_name(d.name)]
        except FileNotFoundError:
            return []

    @staticmethod
    def _wound_files(d: Path) -> builtins.list[Path]:
        try:
            return [f for f in (d / "wounds").iterdir()
                    if valid_name(f.name) and f.name.lower().endswith(WOUND_SUFFIXES + (BOX_SUFFIX,)) and f.is_file()]
        except OSError:
            return []


class _Pending:
    """A write-only stream that keeps what is written until take() hands it on."""

    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, b: bytes) -> int:
        self.data += b
        return len(b)

    def flush(self) -> None:
        pass

    def take(self) -> bytes:
        out, self.data = bytes(self.data), bytearray()
        return out


def zip_chunks(files: list[tuple[Path, str]], chunk_size: int = 1 << 20) -> Iterator[bytes]:
    """A zip of files ((file, name in the zip)), a piece at a time as it is written, reading
    each file in chunk_size pieces: the whole zip is never in memory. Stored, not compressed:
    mp3 and mp4 already are."""
    out = _Pending()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:  # type: ignore[arg-type]
        for file, name in files:
            info = zipfile.ZipInfo.from_file(file, arcname=name)
            with open(file, "rb") as src, zf.open(info, "w") as dst:
                while block := src.read(chunk_size):
                    dst.write(block)
                    yield out.take()
            yield out.take()
    yield out.take()  # the central directory, written as the zip closes
