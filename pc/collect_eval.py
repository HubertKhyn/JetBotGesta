#!/usr/bin/env python3
"""Interactive webcam collector for an independent hand-gesture evaluation set.

Captures raw 21-point MediaPipe landmarks (x, y, z) together with frame width
and height into pc/eval_gestures.csv without touching the training dataset.
"""

import argparse
import csv
import math
import os
import sys
import tempfile
import time
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pc.env_check import ensure_pc_ml_environment  # noqa: E402

LABELS = ("forward", "backward", "left", "right", "none")
GESTURE_HINTS = (
    "5 prstu (otevrena dlan)",
    "0 prstu (zavrena pest)",
    "1 prst (ukazovacek)",
    "2 prsty (V)",
    "jine / 3-4 prsty (STOP)",
)
NUM_LANDMARKS = 21
RAW_CSV_HEADER = ["label", "width", "height"] + [
    "{0}{1}".format(axis, idx) for idx in range(NUM_LANDMARKS) for axis in ("x", "y", "z")
]
DEFAULT_OUTPUT_CSV = _SCRIPT_DIR / "eval_gestures.csv"
DEFAULT_TARGET_PER_CLASS = 40
DEFAULT_CAPTURE_INTERVAL = 0.25
DEFAULT_DISPLAY_SCALE = 1.5
MIN_RECOMMENDED_PER_CLASS = 30
WINDOW_NAME = "JetBotGesta - Eval Collector"


def extract_raw_landmark_row(label_id, hand_landmarks, width, height):
    """Build a validated CSV row [label, width, height, x0, y0, z0, ..., x20, y20, z20]."""
    label_int = int(label_id)
    if not 0 <= label_int < len(LABELS):
        raise ValueError("Label ID must be between 0 and {0}.".format(len(LABELS) - 1))

    width_int = int(width)
    height_int = int(height)
    if width_int <= 0 or height_int <= 0:
        raise ValueError("Frame width and height must be positive integers.")

    points = getattr(hand_landmarks, "landmark", None)
    if points is None or len(points) != NUM_LANDMARKS:
        raise ValueError("Expected exactly {0} hand landmarks.".format(NUM_LANDMARKS))

    coords = []
    for point in points:
        for val in (float(point.x), float(point.y), float(point.z)):
            if not math.isfinite(val):
                raise ValueError("Landmark coordinates must be finite numbers.")
            coords.append(val)

    return [label_int, width_int, height_int] + coords


def load_existing_eval_rows(csv_path):
    """Load and validate previously saved raw landmark rows from csv_path."""
    path = Path(csv_path)
    rows = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("Evaluation CSV is empty: {0}".format(path)) from None

        if header != RAW_CSV_HEADER:
            raise ValueError(
                "Unexpected CSV header in {0}. Expected {1} columns starting with label,width,height.".format(
                    path, len(RAW_CSV_HEADER)
                )
            )

        expected_cols = len(RAW_CSV_HEADER)
        for line_num, raw_row in enumerate(reader, start=2):
            if not raw_row:
                continue
            if len(raw_row) != expected_cols:
                raise ValueError(
                    "Row {0} in {1} has {2} columns, expected {3}.".format(
                        line_num, path, len(raw_row), expected_cols
                    )
                )
            label_id = int(raw_row[0])
            if not 0 <= label_id < len(LABELS):
                raise ValueError("Row {0} in {1} has invalid label {2}.".format(line_num, path, label_id))
            width = int(raw_row[1])
            height = int(raw_row[2])
            if width <= 0 or height <= 0:
                raise ValueError("Row {0} in {1} has invalid dimensions.".format(line_num, path))
            coords = [float(value) for value in raw_row[3:]]
            if not all(math.isfinite(val) for val in coords):
                raise ValueError("Row {0} in {1} contains non-finite landmark coordinates.".format(line_num, path))
            rows.append([label_id, width, height] + coords)

    return rows


def write_eval_rows(csv_path, rows):
    """Atomically write raw evaluation landmark rows with RAW_CSV_HEADER."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".eval_gestures_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(RAW_CSV_HEADER)
            for row in rows:
                writer.writerow(row)
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def count_rows_by_label(rows):
    """Return per-class sample counts ordered by LABELS."""
    counts = [0] * len(LABELS)
    for row in rows:
        label_id = int(row[0])
        if 0 <= label_id < len(LABELS):
            counts[label_id] += 1
    return counts


def _positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("Value must be a finite positive number.")
    return parsed


def _positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Value must be at least 1.")
    return parsed


def _unit_interval(value):
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("Value must be between 0.0 and 1.0.")
    return parsed


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Collect raw MediaPipe hand landmarks from a webcam for independent model evaluation."
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV webcam index (default: 0)")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Destination CSV path (default: %(default)s)",
    )
    parser.add_argument(
        "--target-per-class",
        type=_positive_int,
        default=DEFAULT_TARGET_PER_CLASS,
        help="Target sample count per gesture class (default: %(default)s)",
    )
    parser.add_argument(
        "--capture-interval",
        type=_positive_float,
        default=DEFAULT_CAPTURE_INTERVAL,
        metavar="SECONDS",
        help="Minimum interval between consecutive samples in REC mode to reduce near-duplicates (default: 0.25)",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=_unit_interval,
        default=0.7,
        help="MediaPipe Hands minimum detection confidence (default: 0.7)",
    )
    parser.add_argument(
        "--display-scale",
        type=_positive_float,
        default=DEFAULT_DISPLAY_SCALE,
        metavar="FACTOR",
        help="Initial preview window scale factor (default: 1.5)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Load existing rows from --output and append newly captured samples instead of overwriting",
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="Hide MediaPipe 21-point hand skeleton overlay at startup (toggle anytime with l)",
    )
    return parser.parse_args(argv)


def _draw_hud(cv2, frame, active_label, recording, hand_detected, counts, target_per_class, flash_active):
    frame_h, frame_w = frame.shape[:2]

    cv2.rectangle(frame, (0, 0), (frame_w, 92), (0, 0, 0), -1)
    mode_text = "REC" if recording else "PAUSED"
    mode_color = (0, 0, 255) if recording else (0, 215, 255)
    hand_text = "HAND OK" if hand_detected else "NO HAND"
    hand_color = (0, 255, 0) if hand_detected else (0, 120, 255)

    class_line = "Trida [{0}] {1}: {2}".format(
        active_label, LABELS[active_label], GESTURE_HINTS[active_label]
    )
    cv2.putText(frame, class_line, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, mode_text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
    cv2.putText(frame, "| {0}".format(hand_text), (115, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, hand_color, 2)
    cv2.putText(
        frame,
        "Men polohu, naklon i vzdalenost ruky od kamery",
        (10, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 200, 200),
        1,
    )

    footer_top = max(92, frame_h - 68)
    cv2.rectangle(frame, (0, footer_top), (frame_w, frame_h), (0, 0, 0), -1)
    x_pos = 10
    step_x = max(110, (frame_w - 20) // len(LABELS))
    for idx, name in enumerate(LABELS):
        count = counts[idx]
        if idx == active_label:
            color = (0, 255, 255)
        elif count >= target_per_class:
            color = (0, 230, 0)
        else:
            color = (210, 210, 210)
        label_str = "{0}:{1} {2}/{3}".format(idx, name[:3], count, target_per_class)
        cv2.putText(frame, label_str, (x_pos, footer_top + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
        x_pos += step_x

    help_line = "0-4=trida | Space=REC/pauza | s=1 snimek | u=zpet | l=kostra | q=ulozit a konec"
    cv2.putText(frame, help_line, (10, frame_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 140), 1)

    if flash_active:
        cv2.rectangle(frame, (2, 2), (frame_w - 3, frame_h - 3), (0, 255, 0), 4)


def run_collector(arguments):
    ensure_pc_ml_environment(required_modules=("cv2", "mediapipe"))
    import cv2
    import mediapipe as mp

    output_path = arguments.output.expanduser().resolve()
    if arguments.append and output_path.is_file():
        rows = load_existing_eval_rows(output_path)
        print("Nacteno {0} existujicich vzorku z {1}.".format(len(rows), output_path))
    else:
        rows = []
        if output_path.is_file() and not arguments.append:
            print(
                "Pozor: {0} uz existuje a po zachyceni prvniho vzorku bude prepsan "
                "(pro pokracovani pouzij --append).".format(output_path)
            )

    initial_count = len(rows)
    counts = count_rows_by_label(rows)
    dirty = False

    cap = cv2.VideoCapture(arguments.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera index {0}.".format(arguments.camera))

    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=arguments.min_detection_confidence,
    )
    mp_drawing = mp.solutions.drawing_utils
    mp_hand_connections = mp.solutions.hands.HAND_CONNECTIONS

    active_label = 0
    recording = False
    show_landmarks = not arguments.no_landmarks
    last_capture_at = 0.0
    flash_until = 0.0
    window_initialized = False

    def _capture_sample(label_id, current_lm, width, height, timestamp):
        nonlocal last_capture_at, flash_until, dirty, recording
        if current_lm is None:
            return False
        row = extract_raw_landmark_row(label_id, current_lm, width, height)
        rows.append(row)
        counts[label_id] += 1
        write_eval_rows(output_path, rows)
        dirty = True
        last_capture_at = timestamp
        flash_until = timestamp + 0.12
        if recording and counts[label_id] == arguments.target_per_class:
            recording = False
            print(
                "Trida [{0}] {1} dosahla cile {2} vzorku -> automaticka pauza.".format(
                    label_id, LABELS[label_id], arguments.target_per_class
                )
            )
        return True

    print("Otevrena kamera {0}. Ovladani v okne: 0-4 trida, Space REC/pauza, s 1 snimek, u zpet, l kostra, q konec."
          .format(arguments.camera))

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Chyba cteni snimku z kamery; ukoncuji sber.", file=sys.stderr)
                break

            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hand_lm = result.multi_hand_landmarks[0] if result.multi_hand_landmarks else None
            now = time.monotonic()

            if recording and hand_lm is not None and (now - last_capture_at) >= arguments.capture_interval:
                _capture_sample(active_label, hand_lm, frame_width, frame_height, now)

            if show_landmarks and hand_lm is not None:
                mp_drawing.draw_landmarks(frame, hand_lm, mp_hand_connections)

            _draw_hud(
                cv2,
                frame,
                active_label=active_label,
                recording=recording,
                hand_detected=hand_lm is not None,
                counts=counts,
                target_per_class=arguments.target_per_class,
                flash_active=now < flash_until,
            )

            if not window_initialized:
                window_flags = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL
                cv2.namedWindow(WINDOW_NAME, window_flags)
                win_w = max(1, int(round(frame_width * arguments.display_scale)))
                win_h = max(1, int(round(frame_height * arguments.display_scale)))
                cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
                window_initialized = True

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("0") <= key <= ord("4"):
                active_label = key - ord("0")
                recording = False
            elif key == ord(" "):
                recording = not recording
                last_capture_at = 0.0
            elif key == ord("s"):
                _capture_sample(active_label, hand_lm, frame_width, frame_height, now)
            elif key in (ord("u"), 8):
                if len(rows) > initial_count:
                    removed = rows.pop()
                    counts[int(removed[0])] -= 1
                    write_eval_rows(output_path, rows)
                    dirty = True
            elif key == ord("l"):
                show_landmarks = not show_landmarks
    except KeyboardInterrupt:
        print("\nPreruseno uzivatelem.")
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()

    if dirty:
        write_eval_rows(output_path, rows)

    print("\n=== Souhrn nasbirane evaluacni sady ===")
    print("Soubor: {0}".format(output_path))
    for idx, name in enumerate(LABELS):
        status = "OK" if counts[idx] >= MIN_RECOMMENDED_PER_CLASS else "MALO (< {0})".format(MIN_RECOMMENDED_PER_CLASS)
        print("  [{0}] {1:8s}: {2:3d} vzorku ({3})".format(idx, name, counts[idx], status))
    print("Celkem: {0} vzorku (v teto relaci +{1}).".format(len(rows), len(rows) - initial_count))
    return 0


def main(argv=None):
    arguments = parse_arguments(argv)
    return run_collector(arguments)


if __name__ == "__main__":
    sys.exit(main())
