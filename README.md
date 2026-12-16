# Phase Your Moon
**Moon Phase Detection Using YOLOv8 and OpenCV** - CSC 126 Final Project

## 1. Introduction
Phase Your Moon detects the eight moon phases in images, videos and camera frames using a **custom-trained YOLOv8 object detection model**. It draws bounding boxes, class names and confidence scores, and provides a Tkinter desktop dashboard.

## 2. Objectives
- Train YOLOv8 on a labelled moon-phase dataset and keep the best weights (`best.pt`).
- Evaluate it with real precision, recall, mAP50 and inference-speed measurements.
- Build an OpenCV + Tkinter app for image, video and webcam detection.

## 3. Technologies
Python, Ultralytics YOLOv8, OpenCV, Tkinter, Matplotlib, pandas, Pillow, PyYAML.

## 4. Dataset source and license
- **Dataset:** [Phase Your Moon, version 8](https://universe.roboflow.com/smcm-ai-class/phase-your-moon/dataset/8) on Roboflow Universe, workspace `smcm-ai-class`.
- **License:** CC BY 4.0. Credit: the creators of the dataset (`smcm-ai-class`) and Roboflow.
- The dataset is **not** included in this repository. Download it yourself (see section 11).

## 5. Classes
Class names and IDs are read from the exported `data.yaml` and never reordered. The names (including the original spelling "Wanning Cresent") are: First Quarter Moon, Full Moon, New Moon, Third Quarter Moon, Waning Gibbous Moon, Wanning Cresent Moon, Waxing Cresent Moon, Waxing Gibbous Moon. Run `python -m src.prepare_dataset` to print the real ID mapping.

## 6. Dataset preparation and augmentation
`python -m src.prepare_dataset` reads `data.yaml`, locates the train/valid/test folders, writes `dataset/data_resolved.yaml` (absolute paths), and reports image/label counts, missing labels, corrupted images, invalid boxes and polygon-style labels. It saves sample images with ground-truth boxes and a class-distribution chart in `outputs/dataset_inspection/`.

**Augmentation actually applied** (Ultralytics online augmentation, see `AUGMENTATION` in `src/train.py`):

| Setting | Value | Purpose |
|---|---|---|
| `degrees` | 10 | small rotations |
| `translate` | 0.1 | limited translation |
| `scale` | 0.3 | scale variation |
| `hsv_v` / `hsv_s` / `hsv_h` | 0.4 / 0.4 / 0.015 | brightness, saturation and slight colour variation (Ultralytics has no separate contrast setting) |
| `mosaic` | 1.0 | Ultralytics default, combines four images |
| `fliplr` / `flipud` | 0 / 0 | **disabled**: mirroring turns a waxing phase into a waning phase and would corrupt the labels |

> Fill in here what the Roboflow export itself says about preprocessing/augmentation (shown by `prepare_dataset.py` from `README.roboflow.txt`). Do not list anything that was not applied.

## 7. Model selection
YOLOv8n (nano) was chosen because the dataset is small (about 600 images), it trains quickly on a free GPU or even a CPU, and it runs fast enough for real-time video. Pretrained COCO weights (`yolov8n.pt`) give transfer learning, which helps on small datasets. A larger model can be tried with `--model yolov8s.pt`.

## 8. Training
```bash
python -m src.train                      
python -m src.train --epochs 40 --batch 8 
```
Outputs go to `runs/phase_your_moon/moon_detection/` (weights, logs, `results.csv`, plots). `best.pt` is copied to `models/best.pt`; if that copy is older than the latest run checkpoint, the app automatically uses the newer checkpoint. Training on a laptop CPU can be slow; use Google Colab with a GPU if needed and copy `best.pt` back to `models/`.

## 9. Evaluation
```bash
python -m src.evaluate
```
Evaluates `best.pt` on the validation and test splits and saves to `outputs/evaluation/`: `metrics_*.json`, `per_class_*.csv`, `evaluation_summary.md`, `training_curves.png` (box/class loss, precision, recall, mAP50), confusion matrices and per-class mAP50 charts.

- **Precision:** of the boxes the model predicts, the share that are correct.
- **Recall:** of the real moons, the share the model finds.
- **mAP50:** average precision at IoU 0.5, averaged over classes.
- **Inference speed:** milliseconds per image on your hardware.

Paste your real results here after running the evaluation (all values come from your own run):

| Split | Precision | Recall | mAP50 | Inference (ms) |
|---|---|---|---|---|
| valid | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| test | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

Discuss which classes are strong or weak (see `per_class_*.csv` and the confusion matrix). Neighbouring phases such as Waxing Gibbous and Full Moon are often confused.

## 10. Application features
Run `python main.py`.
- **Dashboard:** app name, description, number of classes, model status.
- **Image detection:** JPG/JPEG/PNG, shows original and annotated images, saves the annotated output.
- **Video detection:** MP4/AVI/MOV/MKV, frame-by-frame detection with a responsive Stop button; the annotated video is saved to `outputs/videos/`.
- **Webcam test (optional):** live preview, capture a frame, detect, save. An ordinary webcam cannot reliably photograph the real moon.
- **Results panel:** phase, confidence, object count, status, processing time. If nothing is detected it shows "No moon detected. Please try another image."
- Inference displays at most one detection per image because the supplied dataset contains one annotated moon per image.

## 11. Installation
```bash
python -m venv venv
venv\Scripts\activate            
pip install -r requirements.txt
```
Linux only: `sudo apt install python3-tk`. Use Python 3.9-3.12. For an NVIDIA GPU, install the CUDA build of PyTorch first (pytorch.org).

**Download the dataset** (either way, `data.yaml` must end up at `dataset/data.yaml`):
1. Manual: open the dataset link, click *Download Dataset*, choose **YOLOv8**, and extract into `dataset/`.
2. Script: `Roboflow(api_key="YOUR_KEY").workspace("smcm-ai-class").project("phase-your-moon").version(8).download("yolov8", location="dataset")` (never commit your API key).

## 12. Running everything
```bash
python -m src.prepare_dataset     
python -m src.train              
python -m src.evaluate          
python main.py                   
python -m src.image_detection my_test_photos   
```

## Final testing (required by the rubric)
Photograph or collect **new** moon images and videos that are not in the dataset. Put photos in a folder and run the batch command above, or use the app and click *Save Annotated Image*. Open `predictions.csv`, fill the `expected_label` and `correct` columns, and include in your documentation: correct detections, wrong classifications, missed detections and an honest discussion of limitations. Do not demonstrate with training images only.

**Demo checklist:** show the dataset samples, the training curves and confusion matrix, then run image, video and webcam modes; show one wrong prediction and explain it.

## 13. Known limitations
- Small dataset (about 600 images); a few images per phase means limited generalization.
- Evaluation reports belong to the checkpoint used to produce them. Re-run `python -m src.evaluate` after training before relying on old metrics; phase predictions can still be wrong even at high confidence, so more varied, correctly labelled images may be needed for reliable classifications.
- Similar phases (Gibbous vs Full, Quarter vs Crescent) can be confused.
- Class labels depend on moon orientation and hemisphere; the horizontal flip is disabled for this reason.
- Photos with clouds, glare, very small moons or heavy over/under-exposure may be missed.
- Webcam mode is a testing feature only.
- Class names keep the original dataset spelling ("Wanning Cresent").

## Credits
Dataset: *Phase Your Moon* by `smcm-ai-class` via Roboflow Universe (CC BY 4.0). Model framework: Ultralytics YOLOv8 (AGPL-3.0).
