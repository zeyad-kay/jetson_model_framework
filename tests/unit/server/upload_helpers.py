"""An upload store with its converter, as a session pairs them, for the uploads' and converters'
tests: `cat` as the audio decoder (so audio.pcm is the uploaded bytes) and a fake remux that
copies the chunk."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Optional

from server.converters import AudioDecoder, VideoRemuxer
from server.uploads import AudioUploadStore, UploadStore, VideoUploadStore


Remux = Callable[[Path, float, Path], Optional[float]]


def make_audio(tmp_path: Path, decoder: Optional[Iterable[str]] = ("cat",)) -> tuple[AudioUploadStore, AudioDecoder]:
    """An open AudioUploadStore and its started AudioDecoder, whose command is `decoder` (None:
    the real one, at 16 kHz)."""
    directory = tmp_path / "s1" / "audio"
    directory.mkdir(parents=True, exist_ok=True)
    store = AudioUploadStore(directory / "audio.aac")
    converter = AudioDecoder(store, directory / "audio.pcm", 16000)
    if decoder is not None:
        cmd = list(decoder)
        converter.decoder_cmd = lambda sampling_rate: cmd  # type: ignore[method-assign]
    store.open()
    converter.start()
    return store, converter


def fake_remux(calls: Optional[list[tuple[bytes, float]]] = None) -> Remux:
    """A remux that copies the chunk as it is and says it lasts 1 s; b"bad" can't be read."""
    def run(chunk: Path, offset: float, out: Path) -> Optional[float]:
        data = chunk.read_bytes()
        if calls is not None:
            calls.append((data, offset))
        if data == b"bad":
            return None
        out.write_bytes(data)
        return 1.0
    return run


def make_video(tmp_path: Path, remux: Optional[Remux] = None,
               real: bool = False) -> tuple[VideoUploadStore, VideoRemuxer]:
    """An open VideoUploadStore and its started VideoRemuxer, whose remux is `remux`
    (fake_remux() if None), or the real one if `real`."""
    directory = tmp_path / "s1" / "video"
    directory.mkdir(parents=True, exist_ok=True)
    store = VideoUploadStore(directory / "chunks")
    converter = VideoRemuxer(store, directory / "video.ts")
    if not real:
        converter.remux = remux or fake_remux()  # type: ignore[method-assign, assignment]
    store.open()
    converter.start()
    return store, converter


def put(store: UploadStore, position: int, data: bytes) -> int:
    """Stores `data` at `position`, as the API does; returns how much is stored now."""
    path = store.temppath()
    try:
        path.write_bytes(data)
        return store.persist(position, path)
    finally:
        path.unlink(missing_ok=True)


def fail_fsync(fd: int) -> None:
    raise OSError(28, "No space left on device")
