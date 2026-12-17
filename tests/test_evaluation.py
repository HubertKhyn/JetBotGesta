import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pc.collect_eval import (
    NUM_LANDMARKS,
    RAW_CSV_HEADER,
    count_rows_by_label,
    extract_raw_landmark_row,
    load_existing_eval_rows,
    write_eval_rows,
)
from pc.collect_eval import (
    parse_arguments as parse_collect_arguments,
)
from pc.evaluate import (
    STOP_CLASS_ID,
    apply_confidence_threshold,
    compute_smoothing_delay_ms,
    count_mlp_parameters,
    naive_normalize_landmarks_no_aspect,
    raw_row_to_landmarks,
    summarize_timings_ms,
)
from pc.evaluate import (
    parse_arguments as parse_eval_arguments,
)
from pc.landmarks import normalize_landmarks


def _make_hand_landmarks(scale_x=1.0, scale_y=1.0, offset_x=0.3, offset_y=0.5):
    points = []
    for i in range(NUM_LANDMARKS):
        points.append(
            SimpleNamespace(
                x=offset_x + 0.01 * i * scale_x,
                y=offset_y - 0.015 * i * scale_y,
                z=-0.002 * i * scale_x,
            )
        )
    return SimpleNamespace(landmark=points)


class EvalCollectorTests(unittest.TestCase):
    def test_raw_csv_header_schema(self):
        self.assertEqual(len(RAW_CSV_HEADER), 3 + NUM_LANDMARKS * 3)
        self.assertEqual(RAW_CSV_HEADER[:6], ["label", "width", "height", "x0", "y0", "z0"])
        self.assertEqual(RAW_CSV_HEADER[-3:], ["x20", "y20", "z20"])

    def test_extract_write_and_reload_raw_rows(self):
        lm = _make_hand_landmarks()
        row0 = extract_raw_landmark_row(0, lm, 640, 480)
        row2 = extract_raw_landmark_row(2, lm, 1280, 720)
        self.assertEqual(len(row0), 66)
        self.assertEqual(row0[:3], [0, 640, 480])

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "eval_gestures.csv"
            write_eval_rows(csv_path, [row0, row2, row0])
            reloaded = load_existing_eval_rows(csv_path)
            self.assertEqual(len(reloaded), 3)
            self.assertEqual(count_rows_by_label(reloaded), [2, 0, 1, 0, 0])
            for orig, loaded in zip(row2, reloaded[1]):
                self.assertAlmostEqual(orig, loaded, places=7)

    def test_extract_rejects_invalid_inputs(self):
        lm = _make_hand_landmarks()
        with self.assertRaises(ValueError):
            extract_raw_landmark_row(5, lm, 640, 480)
        with self.assertRaises(ValueError):
            extract_raw_landmark_row(0, lm, 0, 480)
        with self.assertRaises(ValueError):
            extract_raw_landmark_row(0, SimpleNamespace(landmark=lm.landmark[:5]), 640, 480)
        bad_lm = _make_hand_landmarks()
        bad_lm.landmark[3].x = float("nan")
        with self.assertRaises(ValueError):
            extract_raw_landmark_row(0, bad_lm, 640, 480)

    def test_load_rejects_corrupted_header(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bad.csv"
            csv_path.write_text("label,group_id,f0\n0,0,0.1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_existing_eval_rows(csv_path)

    def test_collect_cli_defaults_and_overrides(self):
        defaults = parse_collect_arguments([])
        self.assertEqual(defaults.camera, 0)
        self.assertEqual(defaults.target_per_class, 40)
        self.assertAlmostEqual(defaults.capture_interval, 0.25)
        self.assertFalse(defaults.append)

        args = parse_collect_arguments(
            ["--camera", "1", "--target-per-class", "50", "--capture-interval", "0.3", "--append", "--no-landmarks"]
        )
        self.assertEqual(args.camera, 1)
        self.assertEqual(args.target_per_class, 50)
        self.assertAlmostEqual(args.capture_interval, 0.3)
        self.assertTrue(args.append)
        self.assertTrue(args.no_landmarks)


class EvaluationHelperTests(unittest.TestCase):
    def test_raw_row_roundtrip_preserves_aspect_invariance_vs_naive(self):
        # Construct identical physical hand in portrait 900x1600 vs landscape 1600x900
        portrait_pts = [
            SimpleNamespace(x=(200.0 + 10.0 * i) / 900.0, y=(800.0 - 20.0 * i) / 1600.0, z=(-5.0 * i) / 900.0)
            for i in range(NUM_LANDMARKS)
        ]
        landscape_pts = [
            SimpleNamespace(x=(400.0 + 10.0 * i) / 1600.0, y=(500.0 - 20.0 * i) / 900.0, z=(-5.0 * i) / 1600.0)
            for i in range(NUM_LANDMARKS)
        ]
        row_p = extract_raw_landmark_row(2, SimpleNamespace(landmark=portrait_pts), 900, 1600)
        row_l = extract_raw_landmark_row(2, SimpleNamespace(landmark=landscape_pts), 1600, 900)

        _, wp, hp, lmp = raw_row_to_landmarks(row_p)
        _, wl, hl, lml = raw_row_to_landmarks(row_l)

        iso_p = normalize_landmarks(lmp, wp, hp)
        iso_l = normalize_landmarks(lml, wl, hl)
        for a, b in zip(iso_p, iso_l):
            self.assertAlmostEqual(a, b, places=5)

        naive_p = naive_normalize_landmarks_no_aspect(lmp)
        naive_l = naive_normalize_landmarks_no_aspect(lml)
        max_diff = max(abs(a - b) for a, b in zip(naive_p, naive_l))
        self.assertGreater(max_diff, 0.2)

    def test_apply_confidence_threshold_matches_production_strict_gt(self):
        probs = [
            [0.95, 0.01, 0.01, 0.02, 0.01],  # accepted -> 0
            [0.80, 0.10, 0.05, 0.03, 0.02],  # exact 0.80 rejected -> STOP (4)
            [0.10, 0.79, 0.05, 0.03, 0.03],  # rejected -> STOP (4)
            [0.01, 0.01, 0.01, 0.01, 0.96],  # accepted none -> 4
        ]
        preds, rejected = apply_confidence_threshold(probs, threshold=0.8)
        self.assertEqual(preds, [0, STOP_CLASS_ID, STOP_CLASS_ID, 4])
        self.assertEqual(rejected, [False, True, True, False])

    def test_count_mlp_parameters_matches_6341(self):
        fake_clf = SimpleNamespace(
            coefs_=[
                SimpleNamespace(size=63 * 64),
                SimpleNamespace(size=64 * 32),
                SimpleNamespace(size=32 * 5),
            ],
            intercepts_=[
                SimpleNamespace(size=64),
                SimpleNamespace(size=32),
                SimpleNamespace(size=5),
            ],
        )
        self.assertEqual(count_mlp_parameters(fake_clf), 6341)

    def test_summarize_timings_and_smoothing_delay(self):
        empty = summarize_timings_ms([])
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["mean"])

        stats = summarize_timings_ms([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(stats["count"], 5)
        self.assertAlmostEqual(stats["mean"], 30.0)
        self.assertAlmostEqual(stats["median"], 30.0)
        self.assertAlmostEqual(stats["p95"], 48.0)

        frames, delay = compute_smoothing_delay_ms(30.0, window_size=7)
        self.assertEqual(frames, 4)
        self.assertAlmostEqual(delay, 4000.0 / 30.0, places=4)
        with self.assertRaises(ValueError):
            compute_smoothing_delay_ms(0.0, window_size=7)
        with self.assertRaises(ValueError):
            compute_smoothing_delay_ms(math.nan, window_size=7)

    def test_eval_cli_defaults_and_overrides(self):
        defaults = parse_eval_arguments([])
        self.assertAlmostEqual(defaults.confidence, 0.8)
        self.assertEqual(defaults.window, 7)
        self.assertEqual(defaults.benchmark_frames, 200)
        self.assertFalse(defaults.no_camera)

        args = parse_eval_arguments(["--no-camera", "--benchmark-frames", "0", "--confidence", "0.9", "--window", "5"])
        self.assertTrue(args.no_camera)
        self.assertEqual(args.benchmark_frames, 0)
        self.assertAlmostEqual(args.confidence, 0.9)
        self.assertEqual(args.window, 5)


if __name__ == "__main__":
    unittest.main()
