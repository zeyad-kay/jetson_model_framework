import json
from pathlib import Path
from typing import Any, Optional

from common.io import write_jpeg, write_json, write_text
from common.log import get_logger
from common.service import WorkerService
from video_service.config import Config
from video_service.reader import FrameReader
from video_service.model import Sam3

log = get_logger(__name__)


class VideoService(WorkerService):
    """Segments each session's video as it is recorded.

    Works through the sessions the server creates (see WorkerService), in its steps:

    reader   a FrameReader: the next frame of <session>/video/video.ts, which the server
             appends to as the session goes on (H.264 in MPEG-TS): {"frame": HxWx3 uint8
             RGB array, "seconds": its position in the video}.
    predict  Sam3.predict(): the objects SAM 3 tracks for the prompt on the frame.
    save     if an object is detected with a score of at least min_score, writes the frame to
             <session>/video/wounds/<seconds>.jpg (the directory is made with the first one), with
             those objects' bounding boxes in <seconds>.box, one "x0 y0 x1 y1" line of pixels
             per box. <seconds> is zero-padded with milliseconds (000012.340), so the names
             sort in video order.
             Then it sets <session>/video/progress.json to {"frames": frames segmented,
             "seconds": the last one's position, "saved", "best_score", "best_seconds"}.
    cleanup  (the base's) stops the model's video and writes video/wounds.done ({"status":
             "ok", "failed" or "abandoned"}), which marks the frames in wounds/ final, even if
             the session failed (its output marker). Before that, finalize_outputs() logs how
             many frames were segmented and saved, and the best score seen and when, so a
             session that saved nothing shows how close it came to min_score.

    A session an earlier run left unfinished (it crashed, or was shut down) carries on from
    the frame after the last one progress.json counts (resume()): the frames before it are
    decoded again, but not segmented.

    The session ends once the server marks video.ts complete (video.ts.done) and its last
    frame is segmented. It also ends if the stream turns out broken, or once nothing in the
    session has changed for abandon_timeout seconds without that marker ("abandoned").
    """

    def __init__(self, config: Config):
        super().__init__("video_service", config.sessions_dir, config.poll_interval, log,
                         status_path=config.status_path, max_session_age=config.max_session_age,
                         abandon_timeout=config.abandon_timeout)
        self.config = config
        # The current session's state, set by resume(), open_reader() and setup().
        self._frames: Optional[FrameReader] = None
        self._output_dir: Optional[Path] = None
        self._progress_path: Optional[Path] = None
        self._stream_logged = False
        self._num_segmented = 0
        self._num_saved = 0
        self._best_score: Optional[float] = None  # the highest detection score of the session
        self._best_seconds = 0.0  # the position in the video of the frame it scored on

    def load_model(self) -> Sam3:
        model = Sam3(prompt=self.config.prompt)
        log.info("model ready: %s (prompt %r)", type(model).__name__, model.prompt)
        return model

    def output_path(self, session_dir: Path) -> Path:
        return session_dir / "video" / "wounds"

    def resume(self, session_dir: Path) -> None:
        """Reads how far an earlier run got (progress.json), and its counts; nothing if there is none."""
        self._progress_path = session_dir / "video" / "progress.json"
        self._num_segmented = self._num_saved = 0
        self._best_score = None
        self._best_seconds = 0.0
        try:
            progress = json.loads(self._progress_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        self._num_segmented, self._num_saved = progress["frames"], progress["saved"]
        self._best_score, self._best_seconds = progress["best_score"], progress["best_seconds"]
        log.info("resuming after frame %d (%.3fs)", self._num_segmented - 1, progress["seconds"])

    def open_reader(self, session_dir: Path) -> FrameReader:
        self._frames = FrameReader(session_dir / "video" / "video.ts", probe_timeout=self.config.probe_timeout,
                                   skip=self._num_segmented)
        return self._frames

    def setup(self, session_dir: Path) -> None:
        self._output_dir = session_dir / "video" / "wounds"
        self._stream_logged = False
        assert self._frames is not None  # set by open_reader()
        log.info("segmenting %s, writing frames with a detection scoring >= %.2f to %s",
                 self._frames.path, self.config.min_score, self._output_dir)
        self._model.start()

    def save(self, inputs: dict, outputs: dict[str, Any]) -> None:
        frames, output_dir, progress_path = self._frames, self._output_dir, self._progress_path
        assert frames is not None and output_dir is not None and progress_path is not None  # set before the loop
        if not self._stream_logged:
            log.info("video stream: %dx%d at %.2f fps", frames.width, frames.height, frames.fps)
            self._stream_logged = True
        min_score = self.config.min_score
        scores = [float(score) for score in outputs["scores"]]
        if scores:
            top = max(scores)
            log.debug("%.3fs: %d object(s), top score %.3f", inputs["seconds"], len(scores), top)
            if self._best_score is None or top > self._best_score:
                self._best_score, self._best_seconds = top, inputs["seconds"]
        kept = [box for score, box in zip(scores, outputs["boxes"]) if score >= min_score]
        if kept:
            # Boxes first, so whoever sees the image can already read its boxes.
            name = f"{inputs['seconds']:010.3f}"
            lines = "".join(" ".join(str(round(float(v))) for v in box) + "\n" for box in kept)
            write_text(output_dir / f"{name}.box", lines)
            write_jpeg(output_dir / f"{name}.jpg", inputs["frame"], self.config.jpeg_quality)
            self._num_saved += 1
        self._num_segmented += 1
        write_json(progress_path, {"frames": self._num_segmented, "seconds": inputs["seconds"],
                                   "saved": self._num_saved, "best_score": self._best_score,
                                   "best_seconds": self._best_seconds})
        if self._num_segmented % 100 == 0:
            log.debug("segmented %d frames (%.2fs), saved %d", self._num_segmented, inputs["seconds"], self._num_saved)

    def finalize_outputs(self) -> None:
        if self._best_score is None:
            best = "no object detected"
        else:
            best = f"best score {self._best_score:.3f} at {self._best_seconds:.3f}s"
        log.info("segmented %d frames, saved %d scoring >= %.2f; %s",
                 self._num_segmented, self._num_saved, self.config.min_score, best)
