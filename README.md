# Phase Your Moon
**Moon Phase Detection Using YOLOv8 and OpenCV** — CSC 126 Final Project  
**Group Members:** Law Che P. Gotgot, Jundy Tautjo, Gio Setarios  
**Institution:** Caraga State University (CCIS), 1st Semester, 2026–2027

## 1. Introduction
Phase Your Moon detects the eight moon phases in images, videos, and camera frames using a **custom-trained YOLOv8 object detection model** (`YOLOv8n`). It draws bounding boxes, class names, and confidence scores, and provides a Tkinter desktop dashboard.

## 2. Objectives
- Train YOLOv8 on a labelled moon-phase dataset and keep the best weights (`models/best.pt`).
- Evaluate it with real precision, recall, mAP50, and inference-speed measurements.
- Build an OpenCV + Tkinter app for image, video, and webcam detection.

## 3. Technologies
Python, Ultralytics YOLOv8, OpenCV, Tkinter, Matplotlib, pandas, Pillow, PyYAML.

## 4. Dataset source and license
- **Dataset:** [Phase Your Moon, version 8](https://universe.roboflow.com/smcm-ai-class/phase-your-moon/dataset/8) on Roboflow Universe, workspace `smcm-ai-class`.
- **License:** CC BY 4.0. Credit: the creators of the dataset (`smcm-ai-class`) and Roboflow.
- Raw dataset files are **not** committed in this repository (`dataset/` holds `.gitkeep`); download them into `dataset/` (see Section 11).

## 5. Classes
Class names and IDs are read from the exported `data.yaml` and never reordered. The names (including the original spelling `"Wanning Cresent"`) are:
0. First Quarter Moon
1. Full Moon
2. New Moon
3. Third Quarter Moon
4. Waning Gibbous Moon
5. Wanning Cresent Moon
6. Waxing Cresent Moon
7. Waxing Gibbous Moon

Run `python -m src.prepare_dataset` to verify paths and print the class-ID mapping.

## 6. Dataset preparation and augmentation
`python -m src.prepare_dataset` reads `data.yaml`, locates the `train`/`valid`/`test` folders, writes `dataset/data_resolved.yaml` (absolute paths), and reports image/label counts, missing labels, corrupted images, invalid boxes, and polygon-style labels. It saves sample images with ground-truth boxes and a class-distribution chart in `outputs/dataset_inspection/`.

**Roboflow export preprocessing (`README.roboflow.txt`):**
- Dataset size reported in export: 600 images (YOLOv8 format).
- Preprocessing applied: EXIF auto-orientation and resize to `640x640` (stretch).
- Augmentations applied in Roboflow export: none.

**Augmentation actually applied** (Ultralytics online augmentation in `src/train.py`):

| Setting | Value | Purpose |
|---|---|---|
| `degrees` | 10 | small rotations |
| `translate` | 0.1 | limited translation |
| `scale` | 0.3 | scale variation |
| `hsv_v` / `hsv_s` / `hsv_h` | 0.4 / 0.4 / 0.015 | brightness, saturation, and slight colour variation |
| `mosaic` | 1.0 | combines four images during early/mid training |
| `fliplr` / `flipud` | 0 / 0 | **disabled**: mirroring swaps waxing and waning phases and corrupts labels |

## 7. Model selection
`YOLOv8n` (nano) was chosen for fast training and real-time inference on consumer hardware (tested with CUDA on an RTX 2050). Pretrained COCO weights (`yolov8n.pt`) provide transfer learning. Larger variants can be tested via `--model yolov8s.pt`.

## 8. Training
```bash
python -m src.train
python -m src.train --epochs 40 --batch 8
