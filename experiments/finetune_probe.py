"""Small CPU-friendly probe of the fine-tuning recipe: how fast does best.pt degrade or recover?

Fine-tunes best.pt on 480 training images at 320 px for 4 epochs and reports mAP on 240 validation images after
each epoch. Only the listed settings differ between runs, so it shows their effect, not final accuracy.

Usage: python experiments/finetune_probe.py      (about 10 minutes in total on a two-core CPU)
"""

import random
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from waste_detector import BASE_DIR  # also sets the local Ultralytics config folder
from ultralytics import YOLO

DATA = BASE_DIR / "dataset.v1i.yolov8"
SETTINGS = {
    "bias warm-up 0.1": dict(warmup_bias_lr=0.1, lr0=0.002, degrees=15.0, perspective=0.0005),
    "bias warm-up 0": dict(warmup_bias_lr=0.0, lr0=0.002, degrees=15.0, perspective=0.0005),
    "no rotation": dict(warmup_bias_lr=0.0, lr0=0.002, degrees=0.0, perspective=0.0),
    "no rotation, lr 0.0005": dict(warmup_bias_lr=0.0, lr0=0.0005, degrees=0.0, perspective=0.0),
}


def make_subset(root: Path) -> Path:
    random.seed(0)
    for split, n in (("train", 480), ("valid", 240)):
        for kind in ("images", "labels"):
            (root / split / kind).mkdir(parents=True)
        for name in random.sample(sorted(p.name for p in (DATA / split / "images").iterdir()), n):
            shutil.copy2(DATA / split / "images" / name, root / split / "images" / name)
            label = Path(name).stem + ".txt"
            shutil.copy2(DATA / split / "labels" / label, root / split / "labels" / label)
    yaml = root / "data.yaml"
    names = "['banana-peel', 'glass', 'metal', 'orange-peel', 'paper', 'plastic', 'styrofoam']"
    yaml.write_text(f"path: {root.as_posix()}\ntrain: train/images\nval: valid/images\nnc: 7\nnames: {names}\n")
    return yaml


def main() -> None:
    if not (DATA / "train" / "images").exists():
        sys.exit(f"Dataset images not found in {DATA}. Download the dataset first (see README).")
    with tempfile.TemporaryDirectory() as tmp:
        yaml = make_subset(Path(tmp) / "subset")
        common = dict(data=str(yaml), imgsz=320, project=str(Path(tmp) / "runs"), exist_ok=True, plots=False, verbose=False)
        base = YOLO(str(BASE_DIR / "best.pt")).val(name="base", **common).box
        lines = [f"{'best.pt before training':26s} mAP50 {base.map50:.3f}  mAP50-95 {base.map:.3f}"]
        for name, options in SETTINGS.items():
            history = []
            model = YOLO(str(BASE_DIR / "best.pt"))
            model.add_callback("on_fit_epoch_end", lambda t, h=history: h.append(
                (t.metrics.get("metrics/mAP50(B)", 0.0), t.metrics.get("metrics/mAP50-95(B)", 0.0))))
            model.train(epochs=4, batch=16, optimizer="AdamW", cos_lr=True, scale=0.7, translate=0.15, hsv_s=0.6,
                        hsv_v=0.45, mosaic=0.8, mixup=0.1, close_mosaic=1, workers=1, save=False, name="probe",
                        **options, **common)
            lines.append(f"{name:26s} " + "  ".join(f"{a:.3f}/{b:.3f}" for a, b in history[:4]))
    print("\nmAP50/mAP50-95 after each epoch\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
