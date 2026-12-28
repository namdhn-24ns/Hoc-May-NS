"""Reproduce the inference-engine measurements used in the report.

Part "steps"     : TP/FP/FN, Precision, Recall, F1 and time per image as each engine step is switched on,
                   plus the confusion matrix of the default configuration (needs the dataset test split).
Part "stability" : false detections on synthetic empty backgrounds, and how often the displayed result changes
                   on simulated video clips (jitter, brightness, noise, motion blur) made from test images.

Usage: python experiments/measure_engine.py [--part steps|stability|all] [--model best.pt]
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from train_improved import create_synthetic_negatives
from waste_detector import BASE_DIR, Detection, TemporalStabilizer, WasteDetector, compute_iou

TEST_DIR = BASE_DIR / "dataset.v1i.yolov8" / "test"
IOU_MATCH = 0.5


def load_labels(img_path: Path, w: int, h: int) -> list:
    """Read one YOLO label file as (class_id, x1, y1, x2, y2) in pixels."""
    boxes = []
    for line in (TEST_DIR / "labels" / f"{img_path.stem}.txt").read_text().splitlines():
        if line.strip():
            c, x, y, bw, bh = map(float, line.split()[:5])
            boxes.append((int(c), (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return boxes


def match(dets: list, truths: list, same_class: bool = True, used: set | None = None) -> list:
    """Greedy matching by confidence. Returns one (detection, truth index or None) pair per detection."""
    used = set() if used is None else used
    pairs = []
    for d in sorted(dets, key=lambda d: d.conf, reverse=True):
        best_iou, best_j = 0.0, None
        for j, t in enumerate(truths):
            if j in used or (same_class and t[0] != d.class_id):
                continue
            iou = compute_iou((d.x1, d.y1, d.x2, d.y2), t[1:])
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou < IOU_MATCH:
            best_j = None
        else:
            used.add(best_j)
        pairs.append((d, best_j))
    return pairs


def prf(tp: int, fp: int, total: int) -> tuple:
    p, r = tp / max(1, tp + fp), tp / max(1, total)
    return p, r, 2 * p * r / max(1e-9, p + r)


def plain_yolo(detector: WasteDetector, frame, conf: float) -> list:
    """YOLO alone: default per-class NMS, one fixed threshold."""
    res = detector.model.predict(frame, conf=conf, imgsz=640, device=detector.device, verbose=False)[0]
    return detector._extract_raw_boxes(res)


def measure_steps(detector: WasteDetector) -> dict:
    paths = sorted((TEST_DIR / "images").iterdir())
    frames = [cv2.imread(str(p)) for p in paths]
    truths = [load_labels(p, f.shape[1], f.shape[0]) for p, f in zip(paths, frames)]
    total = sum(map(len, truths))

    def engine(**options):
        return lambda f: detector.detect(f, conf=0.48, use_smoothing=False, **options)[0]

    configs = [
        ("YOLO, conf 0.25", lambda f: plain_yolo(detector, f, 0.25)),
        ("YOLO, conf 0.48", lambda f: plain_yolo(detector, f, 0.48)),
        ("+ class-agnostic NMS", engine(use_calibrated=False, use_crop_verify=False)),
        ("+ per-class thresholds", engine(use_calibrated=True, use_crop_verify=False)),
        ("+ crop-verify (default)", engine(use_calibrated=True, use_crop_verify=True)),
        ("default + CLAHE", engine(use_calibrated=True, use_crop_verify=True, use_clahe=True)),
        ("default + ROI", engine(use_calibrated=True, use_crop_verify=True, use_roi=True)),
    ]
    configs[0][1](frames[0])  # warm-up, not timed
    print(f"\n== Steps on {len(frames)} test images, {total} objects, {detector.device} ==")
    print(f"{'Configuration':26s} {'TP':>5} {'FP':>5} {'FN':>5} {'P':>7} {'R':>7} {'F1':>7} {'ms':>6}")
    out = {}
    for name, run in configs:
        t0 = time.perf_counter()
        results = [run(f) for f in frames]
        ms = (time.perf_counter() - t0) * 1000 / len(frames)
        flat = [j for dets, tr in zip(results, truths) for _, j in match(dets, tr)]
        tp = sum(j is not None for j in flat)
        fp = len(flat) - tp
        p, r, f1 = prf(tp, fp, total)
        out[name] = dict(tp=tp, fp=fp, fn=total - tp, precision=p, recall=r, f1=f1, ms=ms)
        print(f"{name:26s} {tp:5d} {fp:5d} {total - tp:5d} {p:7.4f} {r:7.4f} {f1:7.4f} {ms:6.0f}")
        if name == "+ crop-verify (default)":
            out["confusion"] = confusion_matrix(detector, results, truths)
    return out


def confusion_matrix(detector: WasteDetector, results: list, truths: list) -> list:
    """Rows: true class, last row = extra boxes. Columns: predicted class, last column = missed objects."""
    n = len(detector.names)
    m = np.zeros((n + 1, n + 1), dtype=int)
    for dets, tr in zip(results, truths):
        used: set = set()
        left = []
        for d, j in match(dets, tr, used=used):  # correct class first
            if j is None:
                left.append(d)
            else:
                m[d.class_id, d.class_id] += 1
        for d, j in match(left, tr, same_class=False, used=used):  # then wrong class
            m[n if j is None else tr[j][0], d.class_id] += 1
        for j, t in enumerate(tr):
            if j not in used:
                m[t[0], n] += 1
    print("Confusion matrix of the default engine (rows true + extra, columns predicted + missed):")
    print(m)
    return m.tolist()


def jittered_clip(img, rng, n_frames: int) -> list:
    """Imitate a handheld webcam: small rotation, scale, shift, exposure change, noise and motion blur."""
    h, w = img.shape[:2]
    clip = []
    for _ in range(n_frames):
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-2.5, 2.5), rng.uniform(0.95, 1.05))
        mat[:, 2] += rng.uniform(-10, 10, 2)
        f = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        f = f * rng.uniform(0.75, 1.2) + rng.normal(0, rng.uniform(3, 14), f.shape)
        f = np.clip(f, 0, 255).astype(np.uint8)
        if rng.random() < 0.35:
            f = cv2.blur(f, (int(rng.integers(3, 8)), 1))
        clip.append(f)
    return clip


def measure_stability(detector: WasteDetector, n_clips: int = 120, n_frames: int = 12) -> dict:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        create_synthetic_negatives(Path(tmp), Path(tmp), 350)
        hits = {"YOLO, conf 0.25": 0, "YOLO, conf 0.48": 0, "engine": 0}
        files = sorted(Path(tmp).glob("*.jpg"))
        for p in files:
            f = cv2.imread(str(p))
            raw = plain_yolo(detector, f, 0.25)
            hits["YOLO, conf 0.25"] += bool(raw)
            hits["YOLO, conf 0.48"] += any(d.conf >= 0.48 for d in raw)
            hits["engine"] += bool(detector.detect(f, use_smoothing=False)[0])
    print(f"\n== Empty synthetic backgrounds with a false detection, out of {len(files)} ==")
    print("  ".join(f"{k}: {v}" for k, v in hits.items()))
    out["false_alarms"] = hits

    rng = np.random.default_rng(7)
    paths = sorted((TEST_DIR / "images").iterdir())
    picked = sorted(rng.choice(len(paths), n_clips, replace=False))
    stat = {k: dict(changed=0, frames=0, tp=0, fp=0, total=0)
            for k in ("YOLO, conf 0.25", "YOLO, conf 0.48", "engine, no smoothing", "engine, smoothing")}
    for i in picked:
        img = cv2.imread(str(paths[i]))
        truth = load_labels(paths[i], img.shape[1], img.shape[0])
        stabilizer, prev = TemporalStabilizer(), {}
        for t, f in enumerate(jittered_clip(img, rng, n_frames)):
            raw = plain_yolo(detector, f, 0.25)
            dets = detector.detect(f, use_smoothing=False)[0]
            views = {"YOLO, conf 0.25": raw, "YOLO, conf 0.48": [d for d in raw if d.conf >= 0.48],
                     "engine, no smoothing": dets, "engine, smoothing": stabilizer.update(dets)}
            for k, view in views.items():
                labels, s = sorted(d.class_id for d in view), stat[k]
                if t >= 3:  # the tracker needs two hits before it shows anything
                    s["frames"] += 1
                    s["changed"] += labels != prev[k]
                if t >= 2:
                    pairs = match(view, truth)
                    s["tp"] += sum(j is not None for _, j in pairs)
                    s["fp"] += sum(j is None for _, j in pairs)
                    s["total"] += len(truth)
                prev[k] = labels
    print(f"\n== {n_clips} simulated clips x {n_frames} frames ==")
    for k, s in stat.items():
        p, r, f1 = prf(s["tp"], s["fp"], s["total"])
        s.update(precision=p, recall=r, f1=f1)
        print(f"{k:22s} changed {s['changed']}/{s['frames']} ({100 * s['changed'] / s['frames']:.1f}%)"
              f"  P {p:.3f}  R {r:.3f}  F1 {f1:.3f}")
    out["clips"] = stat
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the inference-engine measurements")
    parser.add_argument("--part", default="all", choices=["steps", "stability", "all"])
    parser.add_argument("--model", default="best.pt")
    parser.add_argument("--out", default="experiments/engine_results.json", help="Where to save the numbers")
    args = parser.parse_args()
    if not (TEST_DIR / "images").exists():
        sys.exit(f"Test images not found in {TEST_DIR}. Download the dataset first (see README).")

    detector = WasteDetector(model_path=args.model)
    results: dict = {"model": args.model, "device": detector.device}
    if args.part in ("steps", "all"):
        results["steps"] = measure_steps(detector)
    if args.part in ("stability", "all"):
        results["stability"] = measure_stability(detector)
    out_path = BASE_DIR / args.out
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
