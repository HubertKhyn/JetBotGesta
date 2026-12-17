#!/usr/bin/env python3
"""Extract aspect-ratio-invariant MediaPipe hand landmarks into gestures.csv."""

import csv
import hashlib
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pc.env_check import ensure_pc_ml_environment  # noqa: E402
from pc.landmarks import normalize_landmarks  # noqa: E402

LABELS = ("forward", "backward", "left", "right", "none")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DATASET_DIR = _SCRIPT_DIR / "dataset"
OUTPUT_CSV = _SCRIPT_DIR / "gestures.csv"


def _file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ensure_pc_ml_environment(required_modules=("cv2", "mediapipe"))
    import cv2
    import mediapipe as mp

    hands = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
    )
    header = ["label", "group_id"] + ["f{0}".format(i) for i in range(63)]
    group_id = 0
    seen_hashes = set()

    try:
        with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)

            for label_id, name in enumerate(LABELS):
                class_dir = DATASET_DIR / name
                files = sorted(
                    p for p in class_dir.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
                used_images = 0
                used_samples = 0
                duplicates = 0

                for path in files:
                    digest = _file_sha256(path)
                    if digest in seen_hashes:
                        duplicates += 1
                        continue
                    seen_hashes.add(digest)

                    img = cv2.imread(str(path))
                    if img is None:
                        continue

                    height, width = img.shape[:2]
                    image_samples = 0
                    for variant in (img, cv2.flip(img, 1)):  # original + mirrored
                        result = hands.process(cv2.cvtColor(variant, cv2.COLOR_BGR2RGB))
                        if result.multi_hand_landmarks:
                            features = normalize_landmarks(result.multi_hand_landmarks[0], width, height)
                            writer.writerow([label_id, group_id] + features)
                            image_samples += 1

                    if image_samples > 0:
                        used_images += 1
                        used_samples += image_samples
                        group_id += 1

                print(
                    "{0:8s}: {1:3d} files ({2:2d} exact duplicates skipped) -> "
                    "{3:3d} images, {4:3d} samples".format(name, len(files), duplicates, used_images, used_samples)
                )
    finally:
        hands.close()


if __name__ == "__main__":
    main()
