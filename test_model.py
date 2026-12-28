import argparse
from pathlib import Path

import cv2

from waste_detector import BASE_DIR, WasteDetector, sample_image_dir


def evaluate_dataset(detector: WasteDetector, data_yaml: str, split: str) -> None:
    # mAP needs the full precision-recall curve, so keep Ultralytics' defaults (low conf, per-class NMS)
    # instead of the runtime threshold used for display.
    metrics = detector.model.val(
        data=str((BASE_DIR / data_yaml) if not Path(data_yaml).is_absolute() else data_yaml),
        split=split,
        device=detector.device,
        conf=0.001,
        agnostic_nms=False,
        plots=False,
    )
    print("\n=== Evaluation Summary ===")
    print(f"Model      : {detector.model_path.name}")
    print(f"Split      : {split}")
    print(f"Precision  : {metrics.box.mp:.4f}")
    print(f"Recall     : {metrics.box.mr:.4f}")
    print(f"mAP@0.5    : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:95 : {metrics.box.map:.4f}")


def run_images(
    detector: WasteDetector,
    image_paths: list,
    conf: float,
    use_clahe: bool,
    use_crop_verify: bool,
    save_dir: Path | None,
    show_gui: bool,
) -> None:
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    for idx, img_path in enumerate(image_paths):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        dets, stats = detector.detect(
            frame,
            conf=conf,
            use_calibrated=True,
            use_clahe=use_clahe,
            use_roi=False,
            use_crop_verify=use_crop_verify,
            use_smoothing=False,
        )
        annotated = detector.annotate(frame, dets, stats=stats, fps=0.0)
        summary = ", ".join(f"{d.class_name}:{d.conf:.2f}" for d in dets) or "none"
        print(f"[{idx + 1}/{len(image_paths)}] {img_path.name} -> {summary} ({stats['inference_ms']}ms)")

        if save_dir is not None:
            cv2.imwrite(str(save_dir / img_path.name), annotated)

        if show_gui:
            h, w = annotated.shape[:2]
            if h > 800:
                scale = 800 / h
                annotated = cv2.resize(annotated, (int(w * scale), 800))
            cv2.imshow("YOLO Detection Demo (Upgraded)", annotated)
            if (cv2.waitKey(1000) & 0xFF) == ord("q"):
                break

    if show_gui:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Test and Evaluate Waste Detection Model")
    parser.add_argument("--model", default="best.pt", help="Model weights path")
    parser.add_argument("--data-yaml", default="dataset.v1i.yolov8/data.yaml", help="Dataset YAML path")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--evaluate", action="store_true", help="Run Ultralytics validation metrics")
    parser.add_argument("--image", default=None, help="Single image path")
    parser.add_argument("--image-dir", default=None, help="Directory of images (default: dataset test split, or samples/)")
    parser.add_argument("--conf", type=float, default=0.48, help="Base confidence threshold")
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE contrast enhancement")
    parser.add_argument("--no-crop-verify", action="store_true", help="Disable crop verification")
    parser.add_argument("--save-dir", default=None, help="Optional output folder for annotated images")
    parser.add_argument("--no-gui", action="store_true", help="Disable OpenCV preview window")
    parser.add_argument("--step", type=int, default=20, help="Sample stride when iterating --image-dir")
    args = parser.parse_args()

    detector = WasteDetector(model_path=args.model)
    print(f"Loaded {detector.model_path.name} on {detector.device}")

    if args.evaluate:
        evaluate_dataset(detector, args.data_yaml, args.split)
        return

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if args.image:
        p = Path(args.image)
        if not p.is_absolute():
            p = BASE_DIR / p
        paths = [p]
    else:
        d = Path(args.image_dir) if args.image_dir else sample_image_dir()
        if not d.is_absolute():
            d = BASE_DIR / d
        all_imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in exts)
        paths = all_imgs[:: max(1, args.step)] if len(all_imgs) > args.step else all_imgs

    save_dir = Path(args.save_dir) if args.save_dir else None
    run_images(
        detector=detector,
        image_paths=paths,
        conf=args.conf,
        use_clahe=args.clahe,
        use_crop_verify=not args.no_crop_verify,
        save_dir=save_dir,
        show_gui=not args.no_gui,
    )


if __name__ == "__main__":
    main()
