"""
Improved training recipe for real-world webcam waste detection.
Fixes key flaws found in the original training setup:
1. Adds background/negative samples (prevents room/hand/desk false positives).
2. Incorporates user-collected `hard_samples/` automatically if available.
3. Uses higher-capacity backbone option (`yolo11s.pt` / `yolov8s.pt`) + cosine LR.
4. Expands scale/translation/lighting augmentations so smaller handheld camera items are recognized accurately.
5. No rotation or perspective: labels are boxes only, so both would make every training box looser than its object
   (see experiments/box_tightness.py).
"""

import argparse
import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))

import cv2
import numpy as np
from ultralytics import YOLO


def create_synthetic_negatives(train_img_dir: Path, train_lbl_dir: Path, count: int = 350) -> int:
    """Create diverse background-only frames (empty labels) if dataset has 0 negatives."""
    existing = list(train_img_dir.glob("neg_bg_*.jpg"))
    if len(existing) >= count:
        return 0
    rng = np.random.default_rng(123)
    created = 0
    for i in range(count - len(existing)):
        h, w = 640, 640
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        base = rng.integers(30, 220, size=(3,))
        bg[:, :] = base
        # Add wall/desk-like gradients and geometric blocks
        gx = np.linspace(-25, 25, w, dtype=np.float32)[None, :, None]
        bg = np.clip(bg.astype(np.float32) + gx, 0, 255).astype(np.uint8)
        for _ in range(int(rng.integers(3, 12))):
            x1, y1 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
            x2 = min(w, x1 + int(rng.integers(40, 240)))
            y2 = min(h, y1 + int(rng.integers(40, 240)))
            col = tuple(int(c) for c in rng.integers(20, 235, size=3))
            cv2.rectangle(bg, (x1, y1), (x2, y2), col, -1)
        bg = cv2.GaussianBlur(bg, (9, 9), 0)
        noise = rng.normal(0, 6, bg.shape).astype(np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        stem = f"neg_bg_{len(existing) + i:04d}"
        cv2.imwrite(str(train_img_dir / f"{stem}.jpg"), bg)
        (train_lbl_dir / f"{stem}.txt").write_text("", encoding="utf-8")
        created += 1
    return created


def merge_hard_samples(train_img_dir: Path, train_lbl_dir: Path, hard_dir: Path) -> int:
    img_src = hard_dir / "images"
    lbl_src = hard_dir / "labels"
    if not img_src.exists():
        return 0
    copied = 0
    for img_p in img_src.glob("*.jpg"):
        dst_img = train_img_dir / f"hard_{img_p.name}"
        if not dst_img.exists():
            shutil.copy2(img_p, dst_img)
            lbl_p = lbl_src / f"{img_p.stem}.txt"
            dst_lbl = train_lbl_dir / f"hard_{img_p.stem}.txt"
            if lbl_p.exists():
                shutil.copy2(lbl_p, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")
            copied += 1
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="Improved YOLO Training Pipeline for Waste Detection")
    parser.add_argument("--base-model", default="new_improve/yolo11n.pt", help="Pretrained weights (e.g. yolo11s.pt, best.pt)")
    parser.add_argument("--data", default="dataset.v1i.yolov8/data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=0.002, help="Initial learning rate (use about 0.0005 to fine-tune best.pt)")
    parser.add_argument("--add-negatives", type=int, default=350, help="Number of synthetic empty background images")
    parser.add_argument("--device", default=None, help="cuda device id or cpu")
    args = parser.parse_args()

    data_yaml = BASE_DIR / args.data
    ds_root = data_yaml.parent
    train_imgs = ds_root / "train" / "images"
    train_lbls = ds_root / "train" / "labels"

    if args.add_negatives > 0:
        n_neg = create_synthetic_negatives(train_imgs, train_lbls, count=args.add_negatives)
        print(f"Added {n_neg} negative background samples.")

    n_hard = merge_hard_samples(train_imgs, train_lbls, BASE_DIR / "hard_samples")
    print(f"Merged {n_hard} user-captured hard samples.")

    model = YOLO(str(BASE_DIR / args.base_model))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        optimizer="AdamW",
        lr0=args.lr0,
        warmup_bias_lr=0.0,  # the default 0.1 suits SGD; with AdamW it wrecks the pretrained weights
        cos_lr=True,
        patience=15,
        # Better match real webcam scale/position/lighting variations
        scale=0.7,
        translate=0.15,
        degrees=0.0,
        perspective=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.45,
        mosaic=0.8,
        mixup=0.1,
        copy_paste=0.1,
        close_mosaic=10,
        project=str(BASE_DIR / "runs_improved"),
        name="waste_yolo_v2",
    )


if __name__ == "__main__":
    main()
