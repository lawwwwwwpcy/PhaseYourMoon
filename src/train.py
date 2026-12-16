"""Phase 3: train YOLOv8 on the Roboflow 'Phase Your Moon' dataset.

Usage (from the project root):
    python -m src.train                      # defaults: yolov8n, 30 epochs, imgsz 640
    python -m src.train --epochs 40 --batch 8 --model yolov8s.pt
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from src.prepare_dataset import write_resolved_yaml
from src.utils import (DATA_YAML, MODEL_PATH, RUN_NAME, RUNS_DIR,
                       ensure_output_dirs, get_device)

# Augmentation actually passed to Ultralytics (online augmentation during training).
# Keep it mild so moon phases stay recognisable.
AUGMENTATION = {
    "hsv_h": 0.015,     # tiny hue shift (camera colour casts)
    "hsv_s": 0.4,       # saturation variation
    "hsv_v": 0.4,       # brightness variation (exposure differences)
    "degrees": 10.0,    # small rotations (+/-10 deg)
    "translate": 0.1,   # limited translation (10%)
    "scale": 0.3,       # scale variation (+/-30%)
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,      # never flip upside down
    # Horizontal flip is DISABLED on purpose: mirroring a Waxing Crescent gives
    # a Waning Crescent shape (and Gibbous / Quarter likewise), which would
    # corrupt the labels.
    "fliplr": 0.0,
    "mosaic": 1.0,      # Ultralytics default; combines 4 images per sample
    "mixup": 0.0,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLOv8 for moon phase detection")
    p.add_argument("--model", default="yolov8n.pt", help="pretrained weights (default yolov8n.pt)")
    p.add_argument("--epochs", type=int, default=30, help="training epochs (course range 20-50)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=None, help="default: 16 on GPU, 8 on CPU")
    p.add_argument("--device", default=None, help="e.g. 0, cpu, mps (default: auto-detect)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--exist-ok", action="store_true", help="overwrite the previous run folder")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ensure_output_dirs()
    if not DATA_YAML.exists():
        print(f"ERROR: {DATA_YAML} not found. Download the dataset first (see README).")
        return 1

    data_yaml = write_resolved_yaml()
    device = args.device if args.device is not None else get_device()
    batch = args.batch or (16 if str(device) != "cpu" else 8)
    print(f"Device: {device} | batch: {batch} | epochs: {args.epochs} | imgsz: {args.imgsz}")

    from ultralytics import YOLO  # imported late so --help works without it

    model = YOLO(args.model)  # downloads yolov8n.pt on first use
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        workers=args.workers,
        patience=args.patience,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=args.exist_ok,
        plots=True,
        seed=0,
        **AUGMENTATION,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        print(f"ERROR: best.pt not found in {save_dir / 'weights'}")
        return 1
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, MODEL_PATH)
    print(f"\nTraining run folder : {save_dir}")
    print(f"Best weights        : {best}")
    print(f"Copied for the app  : {MODEL_PATH}")
    print("Next: python -m src.evaluate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
