"""Frame-by-frame video detection with OpenCV and YOLOv8."""
from __future__ import annotations

from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

from src.detector import DetectionResult, MoonDetector
from src.utils import VIDEO_EXTENSIONS, VIDEOS_OUT, timestamp


class UnsupportedVideoError(Exception):
    """Raised when a video cannot be opened."""


class VideoSession:
    """Opens a video, yields detections per frame and optionally saves the result."""

    def __init__(self, detector: MoonDetector, path, save: bool = True):
        self.detector = detector
        self.path = Path(path)
        if self.path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise UnsupportedVideoError(
                "Unsupported video format. Use: " + ", ".join(sorted(VIDEO_EXTENSIONS)))
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise UnsupportedVideoError("OpenCV could not open this video (codec not supported?).")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.writer: Optional[cv2.VideoWriter] = None
        self.output_path: Optional[Path] = None
        if save:
            VIDEOS_OUT.mkdir(parents=True, exist_ok=True)
            out = VIDEOS_OUT / f"{self.path.stem}_{timestamp()}.mp4"
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                                     self.fps, (width, height))
            if writer.isOpened():
                self.writer, self.output_path = writer, out

    def frames(self) -> Generator[Tuple[np.ndarray, DetectionResult, int, int], None, None]:
        """Yield (original_frame, result, frame_index, total_frames)."""
        index = 0
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                result = self.detector.predict(frame)
                if self.writer is not None:
                    self.writer.write(result.annotated)
                index += 1
                yield frame, result, index, self.total_frames
        finally:
            self.close()

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None
