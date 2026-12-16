"""Phase 2: inspect and verify the Roboflow YOLOv8 export.

Run from the project root:   python -m src.prepare_dataset

What it does (only real data is reported, nothing is invented):
  * reads dataset/data.yaml and prints the real class IDs / names
  * locates train / valid / test folders and writes dataset/data_resolved.yaml
    with absolute paths (Roboflow's relative paths often break)
  * counts images and labels, finds missing labels, corrupted images,
    invalid boxes and non-bounding-box (polygon) labels
  * saves annotated sample images and a class-distribution chart
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils import (DATA_YAML, DATASET_DIR, INSPECT_OUT, RESOLVED_YAML,  # noqa: E402
                       class_names_from_yaml, ensure_output_dirs, load_yaml)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_FOLDERS = {"train": ["train"], "val": ["valid", "val"], "test": ["test"]}


def find_split_dir(key: str, yaml_value=None) -> Optional[Path]:
    """Find the images folder of a split, trying folder names then the YAML value."""
    for folder in SPLIT_FOLDERS[key]:
        candidate = DATASET_DIR / folder / "images"
        if candidate.is_dir():
            return candidate
    if isinstance(yaml_value, list) and yaml_value:
        yaml_value = yaml_value[0]
    if yaml_value:
        value = str(yaml_value).replace("\\", "/")
        while value.startswith("../"):
            value = value[3:]
        for base in (DATASET_DIR, DATASET_DIR.parent):
            candidate = base / value
            if candidate.is_dir():
                return candidate
    return None


def write_resolved_yaml() -> Path:
    """Write data_resolved.yaml (absolute paths, original class names/order)."""
    cfg = load_yaml(DATA_YAML)
    resolved = {"path": str(DATASET_DIR.resolve())}
    for key in ("train", "val", "test"):
        folder = find_split_dir(key, cfg.get(key))
        if folder is not None:
            resolved[key] = str(folder.resolve())
    resolved["nc"] = len(class_names_from_yaml(cfg))
    resolved["names"] = cfg["names"]  # untouched: keeps original spelling and IDs
    with open(RESOLVED_YAML, "w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved, handle, sort_keys=False, allow_unicode=True)
    return RESOLVED_YAML


def parse_label_file(path: Path, num_classes: int) -> Tuple[List[tuple], List[str], int]:
    """Return (valid boxes, issue messages, number of polygon-style lines)."""
    boxes, issues, polygons = [], [], 0
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            if len(parts) > 5:
                polygons += 1
            issues.append(f"line {line_no}: {len(parts)} values (expected 5)")
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            issues.append(f"line {line_no}: non-numeric value")
            continue
        problems = []
        if not 0 <= cls < num_classes:
            problems.append(f"class id {cls} out of range")
        if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
            problems.append("coordinates outside 0-1")
        if w <= 0 or h <= 0:
            problems.append("zero-size box")
        if problems:
            issues.append(f"line {line_no}: " + ", ".join(problems))
        else:
            boxes.append((cls, x, y, w, h))
    return boxes, issues, polygons


def inspect_split(split: str, images_dir: Path, num_classes: int) -> dict:
    labels_dir = images_dir.parent / "labels"
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    report = {"images_dir": str(images_dir), "num_images": len(images),
              "labels_found": 0, "missing_labels": [], "empty_label_files": 0,
              "corrupted_images": [], "invalid_label_files": {},
              "polygon_lines": 0, "num_boxes": 0, "class_counts": {}}
    for image_path in images:
        if cv2.imread(str(image_path)) is None:
            report["corrupted_images"].append(image_path.name)
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            report["missing_labels"].append(image_path.name)
            continue
        report["labels_found"] += 1
        boxes, issues, polygons = parse_label_file(label_path, num_classes)
        if not boxes and not issues:
            report["empty_label_files"] += 1
        if issues:
            report["invalid_label_files"][label_path.name] = issues
        report["polygon_lines"] += polygons
        report["num_boxes"] += len(boxes)
        for cls, *_ in boxes:
            report["class_counts"][cls] = report["class_counts"].get(cls, 0) + 1
    stems = {p.stem for p in images}
    report["orphan_labels"] = sorted(p.name for p in labels_dir.glob("*.txt")
                                     if p.stem not in stems) if labels_dir.is_dir() else []
    return report


def save_samples(split: str, images_dir: Path, names: Dict[int, str],
                 count: int = 6, seed: int = 42) -> Optional[Path]:
    """Save a grid of images with their ground-truth boxes drawn on them."""
    labels_dir = images_dir.parent / "labels"
    candidates = [p for p in sorted(images_dir.iterdir())
                  if p.suffix.lower() in IMG_EXTS and (labels_dir / f"{p.stem}.txt").exists()]
    if not candidates:
        return None
    chosen = random.Random(seed).sample(candidates, min(count, len(candidates)))
    cols = 3
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, image_path in zip(axes.ravel(), chosen):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        boxes, _, _ = parse_label_file(labels_dir / f"{image_path.stem}.txt", len(names))
        thickness = max(2, int(min(height, width) / 200))
        labels = []
        for cls, x, y, w, h in boxes:
            x1, y1 = int((x - w / 2) * width), int((y - h / 2) * height)
            x2, y2 = int((x + w / 2) * width), int((y + h / 2) * height)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), thickness)
            labels.append(names.get(cls, str(cls)))
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(", ".join(labels) or "(no boxes)", fontsize=10)
    fig.suptitle(f"Ground-truth annotations - {split} split", fontsize=14)
    fig.tight_layout()
    out = INSPECT_OUT / f"samples_{split}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def save_class_distribution(reports: Dict[str, dict], names: Dict[int, str]) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / max(len(reports), 1)
    ids = sorted(names)
    for i, (split, rep) in enumerate(reports.items()):
        counts = [rep["class_counts"].get(c, 0) for c in ids]
        ax.bar(np.arange(len(ids)) + i * width, counts, width, label=split)
    ax.set_xticks(np.arange(len(ids)) + width * (len(reports) - 1) / 2)
    ax.set_xticklabels([f"{c}: {names[c]}" for c in ids], rotation=30, ha="right")
    ax.set_ylabel("Bounding boxes")
    ax.set_title("Class distribution per split (from label files)")
    ax.legend()
    fig.tight_layout()
    out = INSPECT_OUT / "class_distribution.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def print_roboflow_readme() -> None:
    """Show the export's own notes so we only claim preprocessing that really exists."""
    for name in ("README.roboflow.txt", "README.dataset.txt"):
        path = DATASET_DIR / name
        if path.exists():
            print(f"\n--- {name} (first 25 lines) ---")
            print("\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[:25]))


def main() -> int:
    ensure_output_dirs()
    if not DATA_YAML.exists():
        print(f"ERROR: {DATA_YAML} not found.\nDownload Dataset Version 8 from Roboflow "
              "(YOLOv8 format) and extract it into the dataset/ folder.")
        return 1

    cfg = load_yaml(DATA_YAML)
    names = class_names_from_yaml(cfg)
    print("=== data.yaml ===")
    print(DATA_YAML.read_text(encoding="utf-8"))
    print("=== Class ID mapping (as exported) ===")
    for class_id, name in names.items():
        print(f"  {class_id}: {name}")
    print(f"Total classes: {len(names)}")

    resolved = write_resolved_yaml()
    print(f"\nWrote {resolved} (absolute paths for training).")

    reports: Dict[str, dict] = {}
    for key, label in (("train", "train"), ("val", "valid"), ("test", "test")):
        folder = find_split_dir(key, cfg.get(key))
        if folder is None:
            print(f"[{label}] split folder not found - skipped.")
            continue
        reports[label] = inspect_split(label, folder, len(names))

    for split, rep in reports.items():
        print(f"\n=== {split} ===")
        print(f"  images: {rep['num_images']}   label files: {rep['labels_found']}   "
              f"boxes: {rep['num_boxes']}")
        print(f"  missing labels: {len(rep['missing_labels'])}   "
              f"orphan labels: {len(rep['orphan_labels'])}   "
              f"empty label files: {rep['empty_label_files']}")
        print(f"  corrupted images: {len(rep['corrupted_images'])}   "
              f"invalid label files: {len(rep['invalid_label_files'])}   "
              f"polygon lines: {rep['polygon_lines']}")
        for cls in sorted(names):
            print(f"    {cls} {names[cls]:<24} {rep['class_counts'].get(cls, 0)}")
        for fname, issues in list(rep["invalid_label_files"].items())[:5]:
            print(f"  ! {fname}: {issues[0]}")
        samples = save_samples(split, Path(rep["images_dir"]), names)
        if samples:
            print(f"  samples saved: {samples}")

    if reports:
        print(f"\nClass chart saved: {save_class_distribution(reports, names)}")
    print_roboflow_readme()

    report_path = INSPECT_OUT / "inspection_report.json"
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\nFull report: {report_path}")

    total_boxes = sum(r["num_boxes"] for r in reports.values())
    polygons = sum(r["polygon_lines"] for r in reports.values())
    if total_boxes == 0 or polygons > 0:
        print("\nWARNING: dataset does not look like pure bounding-box (detection) labels.")
        return 2
    print("\nOK: bounding-box annotations found. You can now run: python -m src.train")
    return 0


if __name__ == "__main__":
    sys.exit(main())
