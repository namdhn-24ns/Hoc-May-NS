"""How tight are the predicted boxes, and how much does rotation augmentation loosen the training labels?

Part 1 matches each model's detections (conf 0.25) with the test labels and reports IoU and area ratio.
Part 2 simulates Ultralytics' geometric augmentation on box-only labels: the four corners are transformed and
re-boxed, so the new label is larger than the object. The object is assumed to be the ellipse inside its box.

Usage: python experiments/box_tightness.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from experiments.measure_engine import TEST_DIR, load_labels, match, plain_yolo
from waste_detector import BASE_DIR, WasteDetector, compute_iou


def measure_model(weights: str) -> None:
    detector = WasteDetector(model_path=weights)
    ious, ratios = [], []
    for p in sorted((TEST_DIR / "images").iterdir()):
        frame = cv2.imread(str(p))
        truths = load_labels(p, frame.shape[1], frame.shape[0])
        for d, j in match(plain_yolo(detector, frame, 0.25), truths):
            if j is not None:
                t = truths[j][1:]
                ious.append(compute_iou((d.x1, d.y1, d.x2, d.y2), t))
                ratios.append((d.x2 - d.x1) * (d.y2 - d.y1) / ((t[2] - t[0]) * (t[3] - t[1])))
    ious, ratios = np.array(ious), np.array(ratios)
    print(f"{weights:22s} matched {len(ious)}  median IoU {np.median(ious):.3f}  "
          f"IoU >= 0.9: {100 * (ious >= 0.9).mean():.0f}%  area predicted/label {np.median(ratios):.3f}")


def simulate_loosening(degrees: float, perspective: float, n: int = 6000) -> None:
    rng = np.random.default_rng(0)
    boxes = []
    for f in sorted((TEST_DIR.parent / "valid" / "labels").glob("*.txt")):
        boxes += [list(map(float, r.split()[1:5])) for r in f.read_text().splitlines() if r.strip()]
    boxes = np.array(boxes) * 640
    angle = np.linspace(0, 2 * np.pi, 181)
    ratios = []
    for _ in range(n):
        x, y, w, h = boxes[rng.integers(len(boxes))]
        center, persp, rot = np.eye(3), np.eye(3), np.eye(3)
        center[:2, 2] = -320
        persp[2, 0], persp[2, 1] = rng.uniform(-perspective, perspective, 2)
        a = math.radians(rng.uniform(-degrees, degrees))
        rot[:2, :2] = [[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]
        m = rot @ persp @ center

        def boxed_area(points: np.ndarray) -> float:
            q = np.c_[points, np.ones(len(points))] @ m.T
            q = q[:, :2] / q[:, 2:]
            return float(np.prod(q.max(0) - q.min(0)))

        corners = np.array([[x - w / 2, y - h / 2], [x + w / 2, y - h / 2], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]])
        ellipse = np.c_[x + w / 2 * np.cos(angle), y + h / 2 * np.sin(angle)]
        ratios.append(boxed_area(corners) / boxed_area(ellipse))
    print(f"degrees {degrees:4.0f}  perspective {perspective:.4f}  label area / object area: mean {np.mean(ratios):.2f}")


if __name__ == "__main__":
    for w in ("best.pt", "new_improve/best.pt", "tinh_chinh/best.pt"):
        if (BASE_DIR / w).exists():
            measure_model(w)
    for deg, per in ((0, 0.0), (10, 0.0), (15, 0.0), (0, 0.0005), (15, 0.0005)):
        simulate_loosening(deg, per)
