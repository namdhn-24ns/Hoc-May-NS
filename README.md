# Waste Detection and Classification with YOLOv8

[Tiếng Việt](README-vi.md)

Group project for the Machine Learning (NS) course, class 24NS, Vietnam - Korea University of Information and Communication Technology (VKU).

## Team

- Võ Văn Lộc
- Đoàn Huỳnh Ngọc Nam
- Cao Tấn Phát
- Đỗ Cao Trường Sơn
- Huỳnh Văn Vinh

## Overview

Detects waste in images, video and webcam streams, draws a box around each item and assigns it to a disposal group. The model is YOLOv8n with 7 classes:

| Group | Classes |
| --- | --- |
| Organic | `banana-peel`, `orange-peel` |
| Recyclable | `glass`, `metal`, `paper`, `plastic` |
| Hard to recycle | `styrofoam` |

## Structure

```
├── app.py                  # Web app: camera, image upload, live settings
├── waste_detector.py       # Inference engine: YOLO + per-class thresholds, crop check, tracking
├── test_real_time.py       # Webcam or video detection in an OpenCV window
├── test_model.py           # Run on images, evaluate a model
├── train_improved.py       # Retraining with synthetic backgrounds and hard samples
├── experiments/            # Re-measure each engine step and output stability
├── waste_detection.ipynb   # Google Colab training notebook
├── Huan_luyen_Colab.ipynb  # Runs train_improved.py on Colab and compares it with best.pt
├── best.pt                 # Default model
├── new_improve/            # Second model, training logs (runs.zip), COCO weights
├── tinh_chinh/             # Model fine-tuned on Colab, its settings and log
├── samples/                # 7 sample images, one per class
└── dataset.v1i.yolov8/     # Dataset config (images are downloaded separately)
```

## Installation

Requires Python 3.10 or later. An NVIDIA GPU is faster but not required.

```bash
git clone https://github.com/namdhn-24ns/Hoc-May-NS.git
cd Hoc-May-NS
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux, macOS
pip install -r requirements.txt
```

## Usage

### Web app

```bash
python app.py
```

Open `http://127.0.0.1:5000`. There are three tabs: the camera of the machine running the app, the browser's webcam, and image testing.

### Real-time detection

```bash
python test_real_time.py                      # webcam 0
python test_real_time.py --source video.mp4   # video file
```

Hotkeys: `q` quit, `r` ROI zone, `c` CLAHE, `v` crop check, `t` smoothing, `s` save hard sample, `+`/`-` threshold.

### Images and evaluation

```bash
python test_model.py                          # sample images, or the test split if downloaded
python test_model.py --image photo.jpg
python test_model.py --evaluate               # precision, recall, mAP on the test split
python experiments/measure_engine.py          # engine steps, false alarms, stability
python experiments/real_backgrounds.py best.pt tinh_chinh/best.pt   # false alarms on real backgrounds
```

Add `--no-gui --save-dir results` to save annotated images instead of opening a window. `--evaluate` and the `experiments/` scripts need the dataset; `measure_engine.py` takes about 8 minutes on a two-core CPU.

### Retraining

```bash
python train_improved.py --base-model best.pt --epochs 15 --lr0 0.0005
```

The script adds 350 synthetic backgrounds, merges `hard_samples/` if present, and writes to `runs_improved/`. Review the labels in `hard_samples/labels/` before merging, because the model generates them.

## Dataset

[dataset-usskc](https://universe.roboflow.com/phan-vn-khi/dataset-usskc/dataset/1) version 1 on Roboflow Universe, CC BY 4.0. Download it in YOLOv8 format and extract it into `dataset.v1i.yolov8/`.

| Split | Images | Objects |
| --- | --- | --- |
| Train | 8,169 | 9,864 |
| Valid | 628 | 728 |
| Test | 616 | 683 |

The training split holds 2,723 source images, each augmented into 3 versions.

## Results

Measured on the test split with Ultralytics 8.4.264 on CPU:

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- |
| `best.pt` (20 epochs) | 0.858 | 0.856 | 0.894 | 0.824 |
| `new_improve/best.pt` (40 epochs) | 0.841 | 0.785 | 0.863 | 0.741 |
| `tinh_chinh/best.pt` (fine-tuned, 15 epochs) | 0.835 | 0.863 | 0.887 | 0.730 |

`tinh_chinh/best.pt` no longer fires on synthetic backgrounds (0/350 against 176/350 for `best.pt`), but it is no better on real ones (77/244 against 57/244) and its boxes are looser. That run used the settings in `tinh_chinh/args.yaml`; `train_improved.py` has since dropped rotation and starts the bias warm-up from 0.

## Limitations

- Every training image contains a single waste type, so mixed scenes are untested.
- Plastic has the lowest recall (0.68 on the test split) and is often confused with metal and glass.
- CLAHE and ROI are off by default because they lower accuracy on the test split.

## License and sources

For education and research. The dataset is CC BY 4.0; the Ultralytics library is AGPL-3.0.

`best.pt` and `new_improve/best.pt` are pre-existing models. The team fine-tuned `tinh_chinh/best.pt`.
