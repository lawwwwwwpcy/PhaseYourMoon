"""Inference wrapper around the locally trained YOLOv8 model (no training code here)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.utils import NO_MOON_MESSAGE, find_weights, get_device

PALETTE = [(255, 170, 60), (60, 200, 255), (120, 255, 140), (255, 120, 200),
           (80, 160, 255), (200, 255, 90), (255, 90, 90), (190, 140, 255)]  # BGR


class ModelNotFoundError(Exception):
    """Raised when best.pt cannot be found."""


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    box: Tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class DetectionResult:
    detections: List[Detection] = field(default_factory=list)
    annotated: Optional[np.ndarray] = None
    elapsed_ms: float = 0.0

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def top(self) -> Optional[Detection]:
        return max(self.detections, key=lambda d: d.confidence) if self.detections else None

    @property
    def status(self) -> str:
        return f"{self.count} moon(s) detected" if self.detections else NO_MOON_MESSAGE


def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Draw boxes, class names and confidence scores with OpenCV."""
    out = frame.copy()
    height, width = out.shape[:2]
    thickness = max(2, int(round(min(height, width) / 300)))
    scale = max(0.5, min(height, width) / 900)
    for det in detections:
        color = PALETTE[det.class_id % len(PALETTE)]
        x1, y1, x2, y2 = det.box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        text = f"{det.label} {det.confidence * 100:.1f}%"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        top = max(y1 - th - base - 4, 0)
        cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + base + 4), color, -1)
        cv2.putText(out, text, (x1 + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), max(1, thickness - 1), cv2.LINE_AA)
    return out


class MoonDetector:
    """Loads best.pt once and runs detection on BGR frames (OpenCV format)."""

    def __init__(self, weights: Optional[str] = None, conf: float = 0.25,
                 imgsz: int = 640, device=None):
        path = find_weights(weights)
        if path is None or not Path(path).exists():
            raise ModelNotFoundError(
                "Trained weights not found. Train the model first (python -m src.train) "
                "or copy your best.pt into the models/ folder.")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics is not installed. Run: pip install -r requirements.txt") from exc

        self.weights_path = Path(path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device if device is not None else get_device()
        self.model = YOLO(str(self.weights_path))
        self.class_names: Dict[int, str] = dict(self.model.names)

    def predict(self, frame: np.ndarray) -> DetectionResult:
        if frame is None or frame.size == 0:
            raise ValueError("Empty frame received.")
        start = time.perf_counter()
        raw = self.model.predict(source=frame, conf=self.conf, imgsz=self.imgsz,
                                 device=self.device, max_det=1, save=False, verbose=False)[0]
        elapsed = (time.perf_counter() - start) * 1000

        detections: List[Detection] = []
        if raw.boxes is not None and len(raw.boxes) > 0:
            xyxy = raw.boxes.xyxy.cpu().numpy()
            confs = raw.boxes.conf.cpu().numpy()
            classes = raw.boxes.cls.cpu().numpy().astype(int)
            for box, score, cls in zip(xyxy, confs, classes):
                detections.append(Detection(int(cls), self.class_names.get(int(cls), str(cls)),
                                            float(score), tuple(int(v) for v in box)))
            detections.sort(key=lambda d: d.confidence, reverse=True)
        return DetectionResult(detections, draw_detections(frame, detections), elapsed)
