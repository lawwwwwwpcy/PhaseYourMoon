"""Optional webcam testing. A normal webcam usually cannot photograph the real moon,
so use it with a suitable camera, or point it at a moon image on another screen."""
from __future__ import annotations

import cv2
import numpy as np


class CameraError(Exception):
    """Raised when the camera cannot be opened or read."""


class Webcam:
    def __init__(self, index: int = 0):
        self.index = index
        self.cap = None

    def open(self) -> "Webcam":
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            self.release()
            raise CameraError(f"Could not open camera {self.index}. "
                              "Check that it is connected and not used by another app.")
        return self

    def read(self) -> np.ndarray:
        if self.cap is None:
            raise CameraError("Camera is not open.")
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise CameraError("Failed to read a frame from the camera.")
        return frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
