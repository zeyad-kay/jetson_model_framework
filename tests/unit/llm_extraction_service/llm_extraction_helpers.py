"""segments.json as the ASR service writes it, for the extraction service's tests."""

from collections.abc import Iterable
from pathlib import Path

from common.io import write_json


def segment(n: int) -> dict:
    return {"segment_id": n, "start": float(n), "end": n + 0.5,
            "text": [{"word": f"word{n}", "start": float(n), "end": n + 0.5}]}


def write_segments(session_dir: Path, ids: Iterable[int]) -> None:
    """Rewrites segments.json atomically with these segments, as the ASR service does."""
    write_json(session_dir / "transcript" / "segments.json", [segment(n) for n in ids])
