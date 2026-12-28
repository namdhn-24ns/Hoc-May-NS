import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".matplotlib"))

import cv2
import numpy as np
from ultralytics import YOLO


CLASS_META: Dict[str, dict] = {
    "banana-peel": {
        "vi": "Vỏ chuối",
        "group": "Hữu cơ",
        "group_en": "Organic",
        "bgr": (94, 197, 34),
        "hex": "#22c55e",
        "min_conf": 0.55,
    },
    "orange-peel": {
        "vi": "Vỏ cam",
        "group": "Hữu cơ",
        "group_en": "Organic",
        "bgr": (74, 163, 22),
        "hex": "#16a34a",
        "min_conf": 0.52,
    },
    "glass": {
        "vi": "Thủy tinh",
        "group": "Tái chế",
        "group_en": "Recyclable",
        "bgr": (246, 130, 59),
        "hex": "#3b82f6",
        "min_conf": 0.45,
    },
    "metal": {
        "vi": "Kim loại",
        "group": "Tái chế",
        "group_en": "Recyclable",
        "bgr": (233, 165, 14),
        "hex": "#0ea5e9",
        "min_conf": 0.48,
    },
    "paper": {
        "vi": "Giấy",
        "group": "Tái chế",
        "group_en": "Recyclable",
        "bgr": (241, 102, 99),
        "hex": "#6366f1",
        "min_conf": 0.48,
    },
    "plastic": {
        "vi": "Nhựa",
        "group": "Tái chế",
        "group_en": "Recyclable",
        "bgr": (212, 182, 6),
        "hex": "#06b6d4",
        "min_conf": 0.42,
    },
    "styrofoam": {
        "vi": "Xốp",
        "group": "Khó tái chế",
        "group_en": "Non-recyclable",
        "bgr": (68, 68, 239),
        "hex": "#ef4444",
        "min_conf": 0.50,
    },
}


def sample_image_dir() -> Path:
    """Dataset test images when the dataset is present, otherwise the bundled samples/ folder."""
    test_dir = BASE_DIR / "dataset.v1i.yolov8" / "test" / "images"
    return test_dir if test_dir.exists() else BASE_DIR / "samples"


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    conf: float
    raw_conf: float
    verified: bool = False
    track_id: Optional[int] = None


def compute_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """Enhance local contrast in poor or uneven indoor webcam lighting."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def nms_detections(detections: List[Detection], iou_thresh: float = 0.45) -> List[Detection]:
    """Class-agnostic NMS across merged full-frame and ROI detections."""
    if len(detections) <= 1:
        return detections
    ordered = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept: List[Detection] = []
    for det in ordered:
        box = (det.x1, det.y1, det.x2, det.y2)
        if all(compute_iou(box, (k.x1, k.y1, k.x2, k.y2)) < iou_thresh for k in kept):
            kept.append(det)
    return kept


class _Track:
    def __init__(self, track_id: int, det: Detection, window_size: int = 6):
        self.track_id = track_id
        self.box = [det.x1, det.y1, det.x2, det.y2]
        self.votes: deque = deque(maxlen=window_size)
        self.votes.append((det.class_id, det.class_name, det.conf, det.verified))
        self.hits = 1
        self.missed = 0

    def update(self, det: Detection, alpha: float = 0.55) -> None:
        self.box[0] = alpha * det.x1 + (1.0 - alpha) * self.box[0]
        self.box[1] = alpha * det.y1 + (1.0 - alpha) * self.box[1]
        self.box[2] = alpha * det.x2 + (1.0 - alpha) * self.box[2]
        self.box[3] = alpha * det.y2 + (1.0 - alpha) * self.box[3]
        self.votes.append((det.class_id, det.class_name, det.conf, det.verified))
        self.hits += 1
        self.missed = 0

    def to_detection(self) -> Detection:
        scores: Dict[Tuple[int, str], float] = defaultdict(float)
        counts: Dict[Tuple[int, str], int] = defaultdict(int)
        verified_any = False
        for cid, cname, cf, ver in self.votes:
            scores[(cid, cname)] += cf
            counts[(cid, cname)] += 1
            if ver:
                verified_any = True
        best_key = max(scores.keys(), key=lambda k: scores[k])
        avg_conf = scores[best_key] / counts[best_key]
        if self.missed > 0:
            avg_conf *= 0.92 ** self.missed
        return Detection(
            x1=self.box[0],
            y1=self.box[1],
            x2=self.box[2],
            y2=self.box[3],
            class_id=best_key[0],
            class_name=best_key[1],
            conf=avg_conf,
            raw_conf=avg_conf,
            verified=verified_any,
            track_id=self.track_id,
        )


class TemporalStabilizer:
    """Smooths bounding boxes via EMA and stabilizes labels via sliding-window voting."""

    def __init__(self, iou_thresh: float = 0.35, min_hits: int = 2, max_age: int = 3, window_size: int = 6):
        self.iou_thresh = iou_thresh
        self.min_hits = min_hits
        self.max_age = max_age
        self.window_size = window_size
        self._tracks: List[_Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: List[Detection]) -> List[Detection]:
        unmatched_tracks = set(range(len(self._tracks)))
        matched_dets = set()

        pairs: List[Tuple[float, int, int]] = []
        for t_idx, trk in enumerate(self._tracks):
            tbox = tuple(trk.box)
            for d_idx, det in enumerate(detections):
                iou = compute_iou(tbox, (det.x1, det.y1, det.x2, det.y2))
                if iou >= self.iou_thresh:
                    pairs.append((iou, t_idx, d_idx))
        pairs.sort(reverse=True, key=lambda x: x[0])

        for _, t_idx, d_idx in pairs:
            if t_idx in unmatched_tracks and d_idx not in matched_dets:
                self._tracks[t_idx].update(detections[d_idx])
                unmatched_tracks.remove(t_idx)
                matched_dets.add(d_idx)

        for t_idx in unmatched_tracks:
            self._tracks[t_idx].missed += 1

        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets:
                self._tracks.append(_Track(self._next_id, det, window_size=self.window_size))
                self._next_id += 1

        self._tracks = [t for t in self._tracks if t.missed <= self.max_age]
        return [t.to_detection() for t in self._tracks if t.hits >= self.min_hits]


class WasteDetector:
    """Upgraded YOLOv8 waste inference pipeline with calibrated thresholds, ROI zoom, crop verification, and tracking."""

    def __init__(self, model_path: str = "best.pt", device: Optional[str] = None):
        self.base_dir = BASE_DIR
        self.model_path = self._resolve_model_path(model_path)
        self.device = device or self._auto_device()
        self.model = YOLO(str(self.model_path))
        self.names = self.model.names
        self.stabilizer = TemporalStabilizer()
        self.roi_ratio = 0.62

    @staticmethod
    def _auto_device() -> str:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _resolve_model_path(self, model_path: str) -> Path:
        p = Path(model_path)
        if not p.is_absolute():
            p = self.base_dir / p
        if not p.exists():
            raise FileNotFoundError(f"Model not found: {p}")
        return p

    def switch_model(self, model_path: str) -> None:
        resolved = self._resolve_model_path(model_path)
        if resolved != self.model_path:
            self.model_path = resolved
            self.model = YOLO(str(resolved))
            self.names = self.model.names
            self.stabilizer.reset()

    def _threshold_for(self, class_name: str, global_conf: float, use_calibrated: bool) -> float:
        if not use_calibrated:
            return global_conf
        cal = CLASS_META.get(class_name, {}).get("min_conf", global_conf)
        # Shift relative to baseline 0.48 when user moves slider
        delta = global_conf - 0.48
        return float(np.clip(cal + delta, 0.15, 0.90))

    def _extract_raw_boxes(self, result, x_offset: int = 0, y_offset: int = 0) -> List[Detection]:
        out: List[Detection] = []
        if result.boxes is None:
            return out
        for box in result.boxes:
            cid = int(box.cls[0])
            cf = float(box.conf[0])
            cname = self.names[cid] if cid in self.names else f"class_{cid}"
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            out.append(
                Detection(
                    x1=x1 + x_offset,
                    y1=y1 + y_offset,
                    x2=x2 + x_offset,
                    y2=y2 + y_offset,
                    class_id=cid,
                    class_name=cname,
                    conf=cf,
                    raw_conf=cf,
                )
            )
        return out

    def get_roi_bounds(self, width: int, height: int) -> Tuple[int, int, int, int]:
        side = int(min(width, height) * self.roi_ratio)
        cx, cy = width // 2, height // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(width, x1 + side)
        y2 = min(height, y1 + side)
        return x1, y1, x2, y2

    def _crop_verify(self, proc_frame: np.ndarray, det: Detection) -> Detection:
        """Zoom into uncertain detections (matching training scale) to re-verify label and confidence."""
        h, w = proc_frame.shape[:2]
        bw = det.x2 - det.x1
        bh = det.y2 - det.y1
        pad_x = bw * 0.18
        pad_y = bh * 0.18
        cx1 = max(0, int(det.x1 - pad_x))
        cy1 = max(0, int(det.y1 - pad_y))
        cx2 = min(w, int(det.x2 + pad_x))
        cy2 = min(h, int(det.y2 + pad_y))
        if cx2 - cx1 < 32 or cy2 - cy1 < 32:
            return det

        crop = proc_frame[cy1:cy2, cx1:cx2]
        res = self.model.predict(
            crop,
            conf=0.28,
            iou=0.45,
            agnostic_nms=True,
            imgsz=320,
            device=self.device,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return det

        best_box = max(res.boxes, key=lambda b: float(b.conf[0]))
        new_cid = int(best_box.cls[0])
        new_conf = float(best_box.conf[0])
        new_name = self.names[new_cid] if new_cid in self.names else f"class_{new_cid}"

        if new_cid == det.class_id:
            boosted = min(0.99, 0.5 * det.conf + 0.5 * new_conf)
            det.conf = max(det.conf, boosted)
            det.verified = True
        elif new_conf >= max(0.58, det.conf + 0.12):
            det.class_id = new_cid
            det.class_name = new_name
            det.conf = 0.35 * det.conf + 0.65 * new_conf
            det.verified = True
        return det

    def detect(
        self,
        frame: np.ndarray,
        conf: float = 0.48,
        use_calibrated: bool = True,
        use_clahe: bool = False,
        use_roi: bool = False,
        use_crop_verify: bool = True,
        use_smoothing: bool = True,
    ) -> Tuple[List[Detection], dict]:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        frame_area = float(max(1, w * h))
        proc = apply_clahe(frame) if use_clahe else frame

        # Lower pre-filter so crop-verify and per-class thresholds can operate cleanly
        pre_conf = max(0.22, min(conf, 0.35) if use_crop_verify else conf - 0.08)

        res = self.model.predict(
            proc,
            conf=pre_conf,
            iou=0.45,
            agnostic_nms=True,
            imgsz=640,
            device=self.device,
            verbose=False,
        )[0]
        candidates = self._extract_raw_boxes(res)

        if use_roi:
            rx1, ry1, rx2, ry2 = self.get_roi_bounds(w, h)
            roi_crop = proc[ry1:ry2, rx1:rx2]
            if roi_crop.size > 0:
                roi_res = self.model.predict(
                    roi_crop,
                    conf=pre_conf,
                    iou=0.45,
                    agnostic_nms=True,
                    imgsz=480,
                    device=self.device,
                    verbose=False,
                )[0]
                roi_dets = self._extract_raw_boxes(roi_res, x_offset=rx1, y_offset=ry1)
                for rd in roi_dets:
                    rd.verified = True
                candidates.extend(roi_dets)

        candidates = nms_detections(candidates, iou_thresh=0.45)

        filtered: List[Detection] = []
        for det in candidates:
            bw = max(0.0, det.x2 - det.x1)
            bh = max(0.0, det.y2 - det.y1)
            area_ratio = (bw * bh) / frame_area

            # Geometry sanity filter against tiny sensor noise and full-frame background hallucinations
            if area_ratio < 0.004:
                continue
            if area_ratio > 0.90 and det.conf < 0.75:
                continue

            if use_crop_verify and det.conf < 0.62 and 0.008 <= area_ratio <= 0.68:
                det = self._crop_verify(proc, det)

            req_conf = self._threshold_for(det.class_name, conf, use_calibrated)
            if det.conf >= req_conf:
                filtered.append(det)

        final_dets = self.stabilizer.update(filtered) if use_smoothing else filtered
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "inference_ms": round(elapsed_ms, 1),
            "raw_count": len(candidates),
            "final_count": len(final_dets),
        }
        return final_dets, stats

    def annotate(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        show_roi: bool = False,
        stats: Optional[dict] = None,
        fps: float = 0.0,
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        if show_roi:
            rx1, ry1, rx2, ry2 = self.get_roi_bounds(w, h)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (248, 189, 56), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                "ROI FOCUS ZONE",
                (rx1 + 8, max(20, ry1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (248, 189, 56),
                2,
                cv2.LINE_AA,
            )

        for det in detections:
            meta = CLASS_META.get(det.class_name, {})
            color = meta.get("bgr", (0, 255, 0))
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            tag = "*" if det.verified else ""
            label = f"{det.class_name} ({meta.get('group_en', '')}) {det.conf:.0%}{tag}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly1 = max(0, y1 - th - 10)
            cv2.rectangle(canvas, (x1, ly1), (min(w, x1 + tw + 10), ly1 + th + 10), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, ly1 + th + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if stats is not None:
            hud = f"FPS: {fps:.1f} | {stats.get('inference_ms', 0):.0f}ms | Objects: {len(detections)}"
            cv2.rectangle(canvas, (0, 0), (w, 34), (42, 23, 15), -1)
            cv2.putText(canvas, hud, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 232, 226), 2, cv2.LINE_AA)

        return canvas
