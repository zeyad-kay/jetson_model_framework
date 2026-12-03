"""common/io.py's done marker helpers: done_marker() names a file's marker, write_done() writes it.
(Each service's own markers are tested with the service.)"""

import json
from pathlib import Path
from typing import Any

from common.io import done_marker, write_done


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def test_done_marker_helpers(tmp_path: Path) -> None:
    path = tmp_path / "audio.pcm"
    assert done_marker(path) == tmp_path / "audio.pcm.done"
    write_done(path)
    assert read(done_marker(path)) == {"status": "ok"}
    write_done(path, "failed")
    assert read(done_marker(path)) == {"status": "failed"}
