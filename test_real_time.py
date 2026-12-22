import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from waste_detector import BASE_DIR, WasteDetector


def save_hard_sample(frame, detections, out_dir: Path) -> Path:
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    img_path = img_dir / f"sample_{ts}.jpg"
    lbl_path = lbl_dir / f"sample_{ts}.txt"
    cv2.imwrite(str(img_path), frame)

    h, w = frame.shape[:2]
    lines = []
    for d in detections:
        xc = ((d.x1 + d.x2) / 2.0) / w
        yc = ((d.y1 + d.y2) / 2.0) / h
        bw = (d.x2 - d.x1) / w
        bh = (d.y2 - d.y1) / h
        lines.append(f"{d.class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    lbl_path.write_text("\n".join(lines), encoding="utf-8")
    return img_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Upgraded Real-Time YOLOv8 Waste Detection")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0) or video file path")
    parser.add_argument("--model", default="best.pt", help="Model weights path")
    parser.add_argument("--conf", type=float, default=0.48, help="Base confidence threshold")
    parser.add_argument("--roi", action="store_true", help="Enable Center ROI Focus Zone")
    parser.add_argument("--clahe", action="store_true", help="Enable CLAHE low-light contrast enhancement")
    parser.add_argument("--no-crop-verify", action="store_true", help="Disable uncertain crop verification")
    parser.add_argument("--no-smooth", action="store_true", help="Disable temporal tracking & smoothing")
    parser.add_argument("--no-calibrated", action="store_true", help="Disable per-class calibrated thresholds")
    args = parser.parse_args()

    source = int(args.source) if str(args.source).isdigit() else args.source
    detector = WasteDetector(model_path=args.model)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Khong the mo camera/video: {args.source}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    conf = args.conf
    use_roi = args.roi
    use_clahe = args.clahe
    use_crop_verify = not args.no_crop_verify
    use_smooth = not args.no_smooth
    use_calibrated = not args.no_calibrated

    print("Hotkeys: [q] Thoat | [r] ROI | [c] CLAHE | [v] Crop-Verify | [t] Smoothing | [s] Luu mau | [+/-] Conf")

    fps = 0.0
    prev_t = time.perf_counter()
    hard_dir = BASE_DIR / "hard_samples"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            detections, stats = detector.detect(
                frame,
                conf=conf,
                use_calibrated=use_calibrated,
                use_clahe=use_clahe,
                use_roi=use_roi,
                use_crop_verify=use_crop_verify,
                use_smoothing=use_smooth,
            )

            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-4, now - prev_t)
            prev_t = now
            fps = inst_fps if fps == 0.0 else 0.85 * fps + 0.15 * inst_fps

            annotated = detector.annotate(frame, detections, show_roi=use_roi, stats=stats, fps=fps)
            flags = (
                f"Conf:{conf:.2f} | Cal:{int(use_calibrated)} Smooth:{int(use_smooth)} "
                f"Verify:{int(use_crop_verify)} ROI:{int(use_roi)} CLAHE:{int(use_clahe)}"
            )
            cv2.putText(
                annotated,
                flags,
                (10, annotated.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("YOLOv8 Real-Time Waste Detection (Upgraded)", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                use_roi = not use_roi
            elif key == ord("c"):
                use_clahe = not use_clahe
            elif key == ord("v"):
                use_crop_verify = not use_crop_verify
            elif key == ord("t"):
                use_smooth = not use_smooth
                detector.stabilizer.reset()
            elif key in (ord("+"), ord("=")):
                conf = min(0.85, round(conf + 0.03, 2))
            elif key in (ord("-"), ord("_")):
                conf = max(0.20, round(conf - 0.03, 2))
            elif key == ord("s"):
                saved = save_hard_sample(frame, detections, hard_dir)
                print(f"Da luu mau: {saved}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
