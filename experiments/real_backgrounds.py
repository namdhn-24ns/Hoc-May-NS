"""False detections on real empty backgrounds.

The synthetic backgrounds used for training are only coloured blocks, so passing them does not prove much about a real
room. This script cuts the largest square without any labelled object out of each test image (floor, table, wall,
hand...) and counts how many of these crops each model still reports as waste.

Usage: python experiments/real_backgrounds.py [model.pt ...]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from experiments.measure_engine import TEST_DIR, load_labels, plain_yolo
from waste_detector import WasteDetector

MIN_SIDE = 200  # pixels, in the 640 x 640 dataset images
MARGIN = 12     # keep away from the labelled boxes
# Crops that turned out to show unlabelled waste, cardboard, paper or plain padding (checked by eye), by Roboflow hash
SKIP = set("""
    f932d546 d41faf01 dfa75003 7e2f2f88 ad9599c3 6ad41df7 4a692f44 6815265d d7daa7a0 9385dac8
    64f93fae 4a6e6dc3 f1f34ff2 0f0d6a51 e5c2c957 9ffd490b 06e30f9b 11e7a7c3 96691c58 871fc911
    a3d7298d 0ea3a55d acdf88d0 0fabc31c 400a947a 362db7c8 e1b0b7cb 787ebe01 dac0081d 8123c723
    8025169d 0fa49652 bd6a5f12 a907d035 ea906660 12861993 33da84db 7df17a6c 63ccb793 63d126a1
    7ffd3402 10e41ebd
""".split())


def largest_empty_square(w: int, h: int, boxes: list) -> tuple | None:
    """Largest square that touches no box, searched on a coarse grid. Returns (x, y, side)."""
    for side in range(min(w, h), MIN_SIDE - 1, -20):
        for y in range(0, h - side + 1, 20):
            for x in range(0, w - side + 1, 20):
                if all(x + side <= b[1] - MARGIN or x >= b[3] + MARGIN or y + side <= b[2] - MARGIN or y >= b[4] + MARGIN
                       for b in boxes):
                    return x, y, side
    return None


def real_backgrounds() -> list:
    crops = []
    for p in sorted((TEST_DIR / "images").iterdir()):
        if p.name.split(".rf.")[-1][:8] in SKIP:
            continue
        img = cv2.imread(str(p))
        boxes = load_labels(p, img.shape[1], img.shape[0])
        found = largest_empty_square(img.shape[1], img.shape[0], boxes) if boxes else None
        if found:
            x, y, side = found
            crops.append((p.name, cv2.resize(img[y:y + side, x:x + side], (640, 640), interpolation=cv2.INTER_CUBIC)))
    return crops


if __name__ == "__main__":
    crops = real_backgrounds()
    print(f"{len(crops)} real backgrounds cut from the test images")
    for weights in sys.argv[1:] or ["best.pt", "new_improve/best.pt"]:
        detector = WasteDetector(model_path=weights)
        yolo = sum(bool(plain_yolo(detector, c, 0.48)) for _, c in crops)
        engine = sum(bool(detector.detect(c, conf=0.48, use_smoothing=False)[0]) for _, c in crops)
        print(f"{weights:22s} YOLO at 0.48: {yolo} ({100 * yolo / len(crops):.1f}%)   engine: {engine} ({100 * engine / len(crops):.1f}%)")
