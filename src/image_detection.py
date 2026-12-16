"""Image detection helpers (OpenCV I/O + YOLOv8).

Batch mode for your final testing with new photos:
    python -m src.image_detection path/to/test_photos
Saves annotated images plus predictions.csv in outputs/images/batch_<time>/.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from src.detector import DetectionResult, MoonDetector
from src.utils import IMAGE_EXTENSIONS, IMAGES_OUT, ensure_output_dirs, timestamp


class InvalidImageError(Exception):
    """Raised for unsupported or unreadable images."""


def read_image(path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise InvalidImageError("Unsupported format. Please choose a JPG, JPEG or PNG image.")
    try:  # np.fromfile also handles non-ASCII paths on Windows
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError as exc:
        raise InvalidImageError(f"Cannot read file: {exc}") from exc
    if image is None:
        raise InvalidImageError("The file is not a valid or readable image.")
    return image


def write_image(path, image: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buffer = cv2.imencode(ext, image)
    if not ok:
        raise IOError("Could not encode the image for saving.")
    buffer.tofile(str(path.with_suffix(ext)))
    return path.with_suffix(ext)


def detect_image(detector: MoonDetector, path) -> Tuple[np.ndarray, DetectionResult]:
    image = read_image(path)
    return image, detector.predict(image)


def run_batch(folder: str) -> int:
    ensure_output_dirs()
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        print("No JPG/PNG images found in that folder.")
        return 1
    detector = MoonDetector()
    out_dir = IMAGES_OUT / f"batch_{timestamp()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        # Fill expected_label / correct by hand to document errors and missed detections.
        writer.writerow(["file", "num_detections", "top_label", "top_confidence_pct",
                         "time_ms", "expected_label", "correct"])
        for path in files:
            try:
                image, result = detect_image(detector, path)
            except InvalidImageError as exc:
                print(f"skip {path.name}: {exc}")
                continue
            top = result.top
            write_image(out_dir / f"{path.stem}_pred.png", result.annotated)
            writer.writerow([path.name, result.count, top.label if top else "NONE",
                             f"{top.confidence * 100:.1f}" if top else "",
                             f"{result.elapsed_ms:.0f}", "", ""])
            print(f"{path.name}: {top.label + f' ({top.confidence * 100:.1f}%)' if top else 'no moon detected'}")
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.image_detection <folder_with_test_images>")
        sys.exit(1)
    sys.exit(run_batch(sys.argv[1]))
