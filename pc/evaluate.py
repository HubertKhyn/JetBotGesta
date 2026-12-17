#!/usr/bin/env python3
"""Independent cross-subject evaluation, classifier comparison, latency benchmark, and Czech plots.

Evaluates the saved MLP model (pc/gesture_model.joblib) on an independent raw-landmark
webcam dataset (pc/eval_gestures.csv), compares baseline classifiers trained on
pc/gestures.csv, measures MediaPipe + MLP latency/FPS, and exports 300 DPI Czech figures
to docs/figures/ together with docs/METRICS_SUMMARY.md.
"""

import argparse
import datetime
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pc.collect_eval import LABELS, NUM_LANDMARKS, count_rows_by_label, load_existing_eval_rows  # noqa: E402
from pc.env_check import ensure_pc_ml_environment  # noqa: E402
from pc.landmarks import normalize_landmarks  # noqa: E402
from pc.train import build_classifier  # noqa: E402

CZECH_LABELS = ("Vpřed", "Vzad", "Vlevo", "Vpravo", "Stop / Jiné")
STOP_CLASS_ID = 4
DEFAULT_TRAIN_CSV = _SCRIPT_DIR / "gestures.csv"
DEFAULT_EVAL_CSV = _SCRIPT_DIR / "eval_gestures.csv"
DEFAULT_MODEL_PATH = _SCRIPT_DIR / "gesture_model.joblib"
DEFAULT_FIGURES_DIR = _REPO_ROOT / "docs" / "figures"
DEFAULT_SUMMARY_PATH = _REPO_ROOT / "docs" / "METRICS_SUMMARY.md"
DEFAULT_THRESHOLDS = (0.5, 0.7, 0.8, 0.9)
WATCHDOG_MS = 500.0
HEARTBEAT_MS = 100.0


def raw_row_to_landmarks(row):
    """Convert a validated raw eval CSV row into (label_id, width, height, hand_landmarks)."""
    expected_len = 3 + NUM_LANDMARKS * 3
    if len(row) != expected_len:
        raise ValueError("Expected raw landmark row of length {0}, got {1}.".format(expected_len, len(row)))
    label_id = int(row[0])
    width = int(row[1])
    height = int(row[2])
    coords = row[3:]
    points = [
        SimpleNamespace(
            x=float(coords[i * 3]),
            y=float(coords[i * 3 + 1]),
            z=float(coords[i * 3 + 2]),
        )
        for i in range(NUM_LANDMARKS)
    ]
    return label_id, width, height, SimpleNamespace(landmark=points)


def naive_normalize_landmarks_no_aspect(hand_landmarks):
    """Legacy pre-fix normalization without aspect-ratio (width, height) correction.

    Used strictly for inference-time ablation against pc.landmarks.normalize_landmarks.
    """
    points = hand_landmarks.landmark
    if not points:
        raise ValueError("Hand landmarks cannot be empty.")
    x0, y0, z0 = points[0].x, points[0].y, points[0].z
    shifted = [(p.x - x0, p.y - y0, p.z - z0) for p in points]
    scale = max(max(abs(x), abs(y), abs(z)) for x, y, z in shifted) + 1e-6
    return [coord / scale for point in shifted for coord in point]


def apply_confidence_threshold(probs_rows, threshold, stop_class_id=STOP_CLASS_ID):
    """Apply production confidence gating (confidence > threshold else STOP)."""
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0.0 and 1.0.")
    preds = []
    rejected = []
    for row in probs_rows:
        best_idx = 0
        best_prob = float(row[0])
        for idx in range(1, len(row)):
            val = float(row[idx])
            if val > best_prob:
                best_prob = val
                best_idx = idx
        if best_prob > threshold:
            preds.append(best_idx)
            rejected.append(False)
        else:
            preds.append(int(stop_class_id))
            rejected.append(True)
    return preds, rejected


def count_mlp_parameters(clf):
    """Compute the exact number of trainable weights and biases in a fitted MLPClassifier."""
    total = 0
    for array in list(clf.coefs_) + list(clf.intercepts_):
        if hasattr(array, "size"):
            total += int(array.size)
        else:
            for item in array:
                total += len(item) if hasattr(item, "__len__") else 1
    return total


def summarize_timings_ms(samples_ms):
    """Return count, mean, median, p95, min, max for a sequence of millisecond timings."""
    values = sorted(float(v) for v in samples_ms)
    n = len(values)
    if n == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}

    def _percentile(sorted_vals, pct):
        if len(sorted_vals) == 1:
            return sorted_vals[0]
        pos = (pct / 100.0) * (len(sorted_vals) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac

    return {
        "count": n,
        "mean": sum(values) / float(n),
        "median": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "min": values[0],
        "max": values[-1],
    }


def compute_smoothing_delay_ms(fps, window_size=7):
    """Return (frames_required, delay_ms) for a majority-vote transition."""
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("FPS must be a finite positive number.")
    if window_size < 1:
        raise ValueError("Window size must be at least 1.")
    frames_required = (window_size // 2) + 1
    return frames_required, (frames_required / float(fps)) * 1000.0


def detect_cpu_name():
    """Return a human-readable CPU model description for the metrics report."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip():
                        return parts[1].strip()
        except OSError:
            pass
    proc = platform.processor()
    if proc:
        return proc
    return platform.machine() or "neznámé CPU"


def _fmt_cz(value, decimals=1):
    if value is None:
        return "—"
    return "{0:.{1}f}".format(float(value), decimals).replace(".", ",")


def _ensure_matplotlib_writable_cache():
    if os.environ.get("MPLCONFIGDIR"):
        return
    default_dir = Path.home() / ".config" / "matplotlib"
    parent = default_dir.parent
    writable = (default_dir.exists() and os.access(str(default_dir), os.W_OK)) or (
        parent.exists() and os.access(str(parent), os.W_OK)
    )
    if not writable:
        cache_dir = Path(tempfile.gettempdir()) / "jetbotgesta_mplconfig"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_dir)


def _load_eval_features(eval_rows):
    import numpy as np

    labels = []
    iso_features = []
    naive_features = []
    resolutions = set()
    for row in eval_rows:
        label_id, width, height, lm = raw_row_to_landmarks(row)
        labels.append(label_id)
        resolutions.add((width, height))
        iso_features.append(normalize_landmarks(lm, width, height))
        naive_features.append(naive_normalize_landmarks_no_aspect(lm))

    return (
        np.asarray(iso_features, dtype=np.float32),
        np.asarray(naive_features, dtype=np.float32),
        np.asarray(labels, dtype=int),
        sorted(resolutions),
    )


def _evaluate_predictions(y_true, probs, threshold=0.8):
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    label_ids = list(range(len(LABELS)))
    probs_arr = np.asarray(probs, dtype=np.float64)
    raw_preds = probs_arr.argmax(axis=1)
    max_probs = probs_arr.max(axis=1)

    thr_preds_list, rejected_list = apply_confidence_threshold(probs_arr, threshold, stop_class_id=STOP_CLASS_ID)
    thr_preds = np.asarray(thr_preds_list, dtype=int)
    rejected = np.asarray(rejected_list, dtype=bool)

    def _pack(preds):
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_true, preds, labels=label_ids, zero_division=0
        )
        per_class = []
        for idx, name in enumerate(LABELS):
            mask = y_true == idx
            n_cls = int(mask.sum())
            rej_rate = float(rejected[mask].mean() * 100.0) if n_cls > 0 else 0.0
            mean_conf = float(max_probs[mask].mean()) if n_cls > 0 else 0.0
            per_class.append(
                {
                    "id": idx,
                    "label": name,
                    "czech_label": CZECH_LABELS[idx],
                    "support": int(sup[idx]),
                    "precision": float(prec[idx]),
                    "recall": float(rec[idx]),
                    "f1": float(f1[idx]),
                    "rejected_pct": rej_rate,
                    "mean_confidence": mean_conf,
                }
            )
        return {
            "accuracy": float(accuracy_score(y_true, preds)),
            "macro_f1": float(f1_score(y_true, preds, labels=label_ids, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, preds, labels=label_ids, average="weighted", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, preds, labels=label_ids),
            "per_class": per_class,
        }

    return {
        "raw": _pack(raw_preds),
        "thresholded": _pack(thr_preds),
        "threshold": float(threshold),
        "overall_rejected_pct": float(rejected.mean() * 100.0) if len(rejected) else 0.0,
    }


def _run_threshold_sweep(y_true, probs, thresholds=DEFAULT_THRESHOLDS):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    label_ids = list(range(len(LABELS)))
    probs_arr = np.asarray(probs, dtype=np.float64)
    move_mask = y_true != STOP_CLASS_ID
    rows = []
    for thr in thresholds:
        preds_list, rejected_list = apply_confidence_threshold(probs_arr, thr, stop_class_id=STOP_CLASS_ID)
        preds = np.asarray(preds_list, dtype=int)
        rejected = np.asarray(rejected_list, dtype=bool)
        false_motion = (preds != STOP_CLASS_ID) & (preds != y_true)
        rows.append(
            {
                "threshold": float(thr),
                "accuracy": float(accuracy_score(y_true, preds)),
                "macro_f1": float(f1_score(y_true, preds, labels=label_ids, average="macro", zero_division=0)),
                "overall_rejected_pct": float(rejected.mean() * 100.0),
                "movement_rejected_pct": float(rejected[move_mask].mean() * 100.0) if move_mask.any() else 0.0,
                "false_motion_pct": float(false_motion.mean() * 100.0),
            }
        )
    return rows


def _benchmark_single_sample_predict(clf, X_eval, iterations=500, warmup=50):
    n_samples = len(X_eval)
    for i in range(warmup):
        clf.predict_proba(X_eval[i % n_samples : (i % n_samples) + 1])

    timings_ms = []
    for i in range(iterations):
        sample = X_eval[i % n_samples : (i % n_samples) + 1]
        t0 = time.perf_counter()
        clf.predict_proba(sample)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    return summarize_timings_ms(timings_ms)


def _compare_classifiers(X_train, y_train, groups_train, X_eval, y_eval, deployed_mlp, threshold=0.8):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    label_ids = list(range(len(LABELS)))
    cv = StratifiedGroupKFold(n_splits=5)

    specs = [
        ("MLP (64, 32)", build_classifier, deployed_mlp, True),
        (
            "SVC (RBF)",
            lambda: CalibratedClassifierCV(SVC(kernel="rbf", random_state=42), ensemble=False),
            None,
            False,
        ),
        (
            "RandomForest (200)",
            lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1),
            None,
            False,
        ),
        ("kNN (k=5)", lambda: KNeighborsClassifier(n_neighbors=5), None, False),
    ]

    results = []
    for display_name, factory, prefit_model, is_deployed in specs:
        oof_preds = cross_val_predict(factory(), X_train, y_train, groups=groups_train, cv=cv)
        cv_acc = float(accuracy_score(y_train, oof_preds))
        cv_f1 = float(f1_score(y_train, oof_preds, labels=label_ids, average="macro", zero_division=0))

        if prefit_model is not None:
            model = prefit_model
        else:
            model = factory()
            model.fit(X_train, y_train)

        eval_probs = model.predict_proba(X_eval)
        eval_metrics = _evaluate_predictions(y_eval, eval_probs, threshold=threshold)
        latency = _benchmark_single_sample_predict(model, X_eval, iterations=500, warmup=50)

        results.append(
            {
                "name": display_name,
                "is_deployed": is_deployed,
                "cv_accuracy": cv_acc,
                "cv_macro_f1": cv_f1,
                "eval_accuracy_raw": eval_metrics["raw"]["accuracy"],
                "eval_macro_f1_raw": eval_metrics["raw"]["macro_f1"],
                "eval_accuracy_thr": eval_metrics["thresholded"]["accuracy"],
                "eval_macro_f1_thr": eval_metrics["thresholded"]["macro_f1"],
                "latency_ms": latency,
            }
        )
    return results


def _benchmark_offline_classifier(clf, eval_rows, iterations=500, warmup=50):
    import numpy as np

    parsed = [raw_row_to_landmarks(row) for row in eval_rows]
    n_samples = len(parsed)
    for i in range(warmup):
        _, width, height, lm = parsed[i % n_samples]
        feat = np.asarray(normalize_landmarks(lm, width, height), dtype=np.float32).reshape(1, -1)
        clf.predict_proba(feat)

    cls_ms = []
    for i in range(iterations):
        _, width, height, lm = parsed[i % n_samples]
        t0 = time.perf_counter()
        feat = np.asarray(normalize_landmarks(lm, width, height), dtype=np.float32).reshape(1, -1)
        clf.predict_proba(feat)
        cls_ms.append((time.perf_counter() - t0) * 1000.0)

    cls_stats = summarize_timings_ms(cls_ms)
    return {
        "mode": "offline",
        "resolution": None,
        "frames_total": 0,
        "frames_with_hand": 0,
        "frames_without_hand": 0,
        "mediapipe_all_ms": summarize_timings_ms([]),
        "mediapipe_with_hand_ms": summarize_timings_ms([]),
        "mediapipe_without_hand_ms": summarize_timings_ms([]),
        "classifier_ms": cls_stats,
        "classifier_offline_fallback": True,
        "total_pipeline_ms": cls_stats,
        "wall_fps": None,
        "max_pipeline_fps": (1000.0 / cls_stats["mean"]) if cls_stats["mean"] else None,
    }


def _benchmark_live_webcam(
    clf,
    eval_rows,
    camera_index=0,
    num_frames=200,
    warmup_frames=10,
    min_detection_confidence=0.7,
    show_preview=True,
):
    ensure_pc_ml_environment(required_modules=("cv2", "mediapipe", "numpy"))
    import cv2
    import mediapipe as mp
    import numpy as np

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera index {0} for latency benchmark.".format(camera_index))

    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=min_detection_confidence,
    )
    window_name = "JetBotGesta - Benchmark latence"
    mp_all_ms = []
    mp_with_hand_ms = []
    mp_without_hand_ms = []
    cls_with_hand_ms = []
    total_with_hand_ms = []
    total_all_ms = []
    resolution = None

    print(
        "Spoustim benchmark latence na webkamere ({0} warmup + {1} merenych snimku). "
        "Drz prosim ruku v zaberu kamery...".format(warmup_frames, num_frames)
    )

    wall_start = None
    measured = 0
    try:
        total_needed = warmup_frames + num_frames
        for step in range(total_needed):
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Varovani: kamera prestala vracet snimky po {0} meritelných snimcich.".format(measured))
                break

            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]
            resolution = (frame_w, frame_h)

            if step == warmup_frames:
                wall_start = time.perf_counter()

            t0 = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            t1 = time.perf_counter()
            mp_ms = (t1 - t0) * 1000.0

            hand_detected = bool(result.multi_hand_landmarks)
            cls_ms = 0.0
            if hand_detected:
                t2 = time.perf_counter()
                features = np.asarray(
                    normalize_landmarks(result.multi_hand_landmarks[0], frame_w, frame_h),
                    dtype=np.float32,
                ).reshape(1, -1)
                clf.predict_proba(features)
                t3 = time.perf_counter()
                cls_ms = (t3 - t2) * 1000.0

            if step >= warmup_frames:
                measured += 1
                mp_all_ms.append(mp_ms)
                total_all_ms.append(mp_ms + cls_ms)
                if hand_detected:
                    mp_with_hand_ms.append(mp_ms)
                    cls_with_hand_ms.append(cls_ms)
                    total_with_hand_ms.append(mp_ms + cls_ms)
                else:
                    mp_without_hand_ms.append(mp_ms)

            if show_preview:
                phase = "WARMUP {0}/{1}".format(step + 1, warmup_frames) if step < warmup_frames else (
                    "BENCHMARK {0}/{1}".format(measured, num_frames)
                )
                status = "HAND OK" if hand_detected else "NO HAND (ukaz ruku!)"
                color = (0, 255, 0) if hand_detected else (0, 120, 255)
                cv2.rectangle(frame, (0, 0), (frame_w, 64), (0, 0, 0), -1)
                cv2.putText(frame, "{0} | {1}".format(phase, status), (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(
                    frame,
                    "MediaPipe: {0:.1f} ms | MLP: {1:.2f} ms | q=ukoncit".format(mp_ms, cls_ms),
                    (10, 54),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    1,
                )
                cv2.imshow(window_name, frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        wall_elapsed = (time.perf_counter() - wall_start) if wall_start is not None else 0.0
        cap.release()
        hands.close()
        if show_preview:
            cv2.destroyAllWindows()

    offline_fallback = False
    if len(cls_with_hand_ms) >= 10:
        cls_stats = summarize_timings_ms(cls_with_hand_ms)
        total_stats = summarize_timings_ms(total_with_hand_ms)
        primary_mp_stats = summarize_timings_ms(mp_with_hand_ms)
    else:
        offline_fallback = True
        offline = _benchmark_offline_classifier(clf, eval_rows)
        cls_stats = offline["classifier_ms"]
        primary_mp_stats = summarize_timings_ms(mp_all_ms)
        total_stats = summarize_timings_ms([v + (cls_stats["mean"] or 0.0) for v in mp_all_ms])

    wall_fps = (measured / wall_elapsed) if (measured > 0 and wall_elapsed > 0.0) else None
    max_pipeline_fps = (1000.0 / total_stats["mean"]) if total_stats["mean"] else None

    return {
        "mode": "webcam",
        "resolution": resolution,
        "frames_total": measured,
        "frames_with_hand": len(mp_with_hand_ms),
        "frames_without_hand": len(mp_without_hand_ms),
        "mediapipe_all_ms": summarize_timings_ms(mp_all_ms),
        "mediapipe_with_hand_ms": summarize_timings_ms(mp_with_hand_ms),
        "mediapipe_without_hand_ms": summarize_timings_ms(mp_without_hand_ms),
        "mediapipe_primary_ms": primary_mp_stats,
        "classifier_ms": cls_stats,
        "classifier_offline_fallback": offline_fallback,
        "total_pipeline_ms": total_stats,
        "wall_fps": wall_fps,
        "max_pipeline_fps": max_pipeline_fps,
    }


def _configure_matplotlib():
    _ensure_matplotlib_writable_cache()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
        }
    )
    return plt


def _plot_confusion_matrices(plt, eval_report, output_path):
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.0), dpi=300)
    panels = [
        (
            axes[0],
            eval_report["raw"],
            "Surový výstup (argmax)\nPřesnost: {0} % | Macro F1: {1}".format(
                _fmt_cz(eval_report["raw"]["accuracy"] * 100.0, 1),
                _fmt_cz(eval_report["raw"]["macro_f1"], 3),
            ),
        ),
        (
            axes[1],
            eval_report["thresholded"],
            "Produkční práh jistoty > {0} → STOP\nPřesnost: {1} % | Macro F1: {2}".format(
                _fmt_cz(eval_report["threshold"], 1),
                _fmt_cz(eval_report["thresholded"]["accuracy"] * 100.0, 1),
                _fmt_cz(eval_report["thresholded"]["macro_f1"], 3),
            ),
        ),
    ]

    for ax, data, title in panels:
        cm = data["confusion_matrix"]
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm.astype(float), np.where(row_sums == 0, 1, row_sums)) * 100.0

        im = ax.imshow(pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_title(title, fontweight="bold", pad=12)
        ax.set_xticks(range(len(CZECH_LABELS)))
        ax.set_yticks(range(len(CZECH_LABELS)))
        ax.set_xticklabels(CZECH_LABELS, rotation=22, ha="right")
        ax.set_yticklabels(CZECH_LABELS)
        ax.set_xlabel("Predikovaná třída", fontweight="bold")
        ax.set_ylabel("Skutečná třída", fontweight="bold")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val_pct = pct[i, j]
                text_color = "white" if val_pct >= 55.0 else "#1a1a1a"
                pct_str = "100 %" if abs(val_pct - 100.0) < 0.05 else "{0} %".format(_fmt_cz(val_pct, 1))
                ax.text(
                    j,
                    i,
                    "{0}\n({1})".format(int(cm[i, j]), pct_str),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9.5,
                    fontweight="bold" if i == j else "normal",
                )

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Podíl ze skutečné třídy (%)", fontsize=10.5)

    fig.suptitle(
        "Matice záměn MLP (64, 32) na nezávislé sadě z živé webkamery",
        fontsize=15.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison(plt, comparison_rows, output_path):
    import numpy as np
    from matplotlib.patches import Patch

    names = [r["name"] for r in comparison_rows]
    accs = [r["eval_accuracy_raw"] * 100.0 for r in comparison_rows]
    f1s = [r["eval_macro_f1_raw"] * 100.0 for r in comparison_rows]
    lat_mean = [r["latency_ms"]["mean"] for r in comparison_rows]
    lat_p95 = [r["latency_ms"]["p95"] for r in comparison_rows]

    x = np.arange(len(names))
    width = 0.38

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=300)

    bars_acc = ax1.bar(x - width / 2, accs, width, label="Přesnost (Accuracy)", color="#1f77b4", edgecolor="#124a73")
    bars_f1 = ax1.bar(x + width / 2, f1s, width, label="Macro F1", color="#2ca02c", edgecolor="#1a631a")
    ax1.set_title("Přesnost na nezávislé webkameře (argmax)", fontweight="bold", pad=10)
    ax1.set_ylabel("Skóre (%)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right")
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True)

    for bars in (bars_acc, bars_f1):
        for bar in bars:
            height = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 1.5,
                "{0} %".format(_fmt_cz(height, 1)),
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )

    bar_colors = ["#d62728" if r["is_deployed"] else "#6c757d" for r in comparison_rows]
    bars_lat = ax2.bar(x, lat_mean, width=0.52, color=bar_colors, edgecolor="#222222")
    p95_scatter = ax2.scatter(x, lat_p95, color="#111111", zorder=5, s=45, marker="D", label="95. percentil (p95)")
    ax2.set_title("Inferenční latence 1 snímku (predict_proba)", fontweight="bold", pad=10)
    ax2.set_ylabel("Čas na 1 snímek (ms)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right")
    max_lat = max(lat_p95) if lat_p95 else 1.0
    ax2.set_ylim(0, max_lat * 1.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    legend_handles = [
        Patch(facecolor="#d62728", edgecolor="#222222", label="MLP (nasazený model)"),
        Patch(facecolor="#6c757d", edgecolor="#222222", label="Baseline klasifikátory"),
        p95_scatter,
    ]
    ax2.legend(handles=legend_handles, loc="upper left", frameon=True)

    for idx, bar in enumerate(bars_lat):
        top = max(lat_mean[idx], lat_p95[idx])
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            top + max_lat * 0.03,
            "{0} ms\n(p95: {1})".format(_fmt_cz(lat_mean[idx], 2), _fmt_cz(lat_p95[idx], 2)),
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold" if comparison_rows[idx]["is_deployed"] else "normal",
        )

    fig.suptitle(
        "Srovnání klasifikátorů (trénink: gestures.csv → test: nezávislá webkamera)",
        fontsize=15.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_mlp_loss_curve(plt, loss_curve, param_count, output_path):
    epochs = list(range(1, len(loss_curve) + 1))
    start_loss = float(loss_curve[0])
    end_loss = float(loss_curve[-1])

    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=300)
    ax.plot(epochs, loss_curve, color="#1f77b4", linewidth=2.4, label="Cross-Entropy (Log Loss)")
    ax.fill_between(epochs, loss_curve, color="#1f77b4", alpha=0.12)
    ax.scatter([1, len(loss_curve)], [start_loss, end_loss], color="#d62728", s=50, zorder=5)

    ax.annotate(
        "Epocha 1: {0}".format(_fmt_cz(start_loss, 3)),
        xy=(1, start_loss),
        xytext=(max(8, int(len(loss_curve) * 0.12)), start_loss * 0.92),
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.2},
        fontsize=10.5,
        fontweight="bold",
    )
    ax.annotate(
        "Epocha {0}: {1}".format(len(loss_curve), _fmt_cz(end_loss, 5)),
        xy=(len(loss_curve), end_loss),
        xytext=(int(len(loss_curve) * 0.56), max(start_loss * 0.22, end_loss + 0.15)),
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.2},
        fontsize=10.5,
        fontweight="bold",
    )

    ax.set_title(
        "Konvergence neuronové sítě MLPClassifier (64, 32)\n"
        "Architektura 63 → 64 → 32 → 5 ({0} parametrů) | Adam | ReLU + Softmax".format(
            "{0:,}".format(param_count).replace(",", " ")
        ),
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Epocha trénování", fontweight="bold")
    ax.set_ylabel("Trénovací ztráta (Log Loss)", fontweight="bold")
    ax.set_xlim(1, len(loss_curve) + 3)
    ax.set_ylim(0, start_loss * 1.08)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_latency_breakdown(plt, bench, window_size, output_path):
    import numpy as np

    if bench["mode"] == "webcam":
        mp_stats = bench["mediapipe_primary_ms"]
        cls_stats = bench["classifier_ms"]
        tot_stats = bench["total_pipeline_ms"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=300)

        categories = ["MediaPipe Hands\n(CNN detekce)", "Normalizace\n+ MLP (64, 32)", "Celkem zpracování\nna PC"]
        means = [mp_stats["mean"] or 0.0, cls_stats["mean"] or 0.0, tot_stats["mean"] or 0.0]
        medians = [mp_stats["median"] or 0.0, cls_stats["median"] or 0.0, tot_stats["median"] or 0.0]
        p95s = [mp_stats["p95"] or 0.0, cls_stats["p95"] or 0.0, tot_stats["p95"] or 0.0]

        x = np.arange(len(categories))
        w = 0.25
        b1 = ax1.bar(x - w, means, w, label="Průměr", color="#1f77b4")
        b2 = ax1.bar(x, medians, w, label="Medián", color="#2ca02c")
        b3 = ax1.bar(x + w, p95s, w, label="95. percentil (p95)", color="#ff7f0e")
        ax1.axhline(33.33, color="#d62728", linestyle="--", linewidth=1.6, label="Rozpočet 30 FPS (33,3 ms)")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + max(max(p95s), 33.33) * 0.02,
                    _fmt_cz(h, 2 if h < 1.0 else 1),
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                )

        fps_label = _fmt_cz(bench["wall_fps"], 1) if bench["wall_fps"] else "—"
        max_fps_label = _fmt_cz(bench["max_pipeline_fps"], 1) if bench["max_pipeline_fps"] else "—"
        ax1.set_title(
            "Rozpad latence zpracování na PC\nReálná kamera: {0} FPS | Max. ML pipeline: {1} FPS".format(
                fps_label, max_fps_label
            ),
            fontweight="bold",
            pad=10,
        )
        ax1.set_ylabel("Čas (ms)", fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories)
        ax1.set_ylim(0, max(max(p95s), 35.0) * 1.24)
        ax1.grid(axis="y", linestyle="--", alpha=0.45)
        ax1.legend(loc="upper left", frameon=True, fontsize=9.5)

        ref_fps = bench["wall_fps"] or 30.0
        frames_needed, smooth_delay_ms = compute_smoothing_delay_ms(ref_fps, window_size=window_size)
        budget_labels = [
            "Zpracování 1 snímku\n(MediaPipe + MLP)",
            "UDP heartbeat\n(perioda posílání)",
            "Vyhlazení majority-vote\n({0} z {1} snímků)".format(frames_needed, window_size),
            "Bezpečnostní watchdog\nna JetBotovi (STOP)",
        ]
        budget_vals = [tot_stats["mean"] or 0.0, HEARTBEAT_MS, smooth_delay_ms, WATCHDOG_MS]
        budget_colors = ["#1f77b4", "#17becf", "#ff7f0e", "#d62728"]

        y_pos = np.arange(len(budget_labels))
        hbars = ax2.barh(y_pos, budget_vals, color=budget_colors, edgecolor="#222222", height=0.56)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(budget_labels)
        ax2.invert_yaxis()
        ax2.set_xlabel("Čas (ms)", fontweight="bold")
        ax2.set_title("Časový rozpočet systému vůči 500ms watchdogu", fontweight="bold", pad=10)
        ax2.set_xlim(0, WATCHDOG_MS * 1.28)
        ax2.grid(axis="x", linestyle="--", alpha=0.45)

        for bar in hbars:
            val = bar.get_width()
            ax2.text(
                val + 8.0,
                bar.get_y() + bar.get_height() / 2.0,
                "{0} ms".format(_fmt_cz(val, 1)),
                va="center",
                ha="left",
                fontsize=10.5,
                fontweight="bold",
            )

        fig.suptitle("Výkonnostní benchmark a časová rezerva řízení JetBota", fontsize=15.0, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    # Offline fallback chart when run with --no-camera
    cls_stats = bench["classifier_ms"]
    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=300)
    metrics = ["Průměr", "Medián", "95. percentil (p95)"]
    vals = [cls_stats["mean"] or 0.0, cls_stats["median"] or 0.0, cls_stats["p95"] or 0.0]
    bars = ax.bar(metrics, vals, color=["#1f77b4", "#2ca02c", "#ff7f0e"], width=0.5, edgecolor="#222222")
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(vals) * 0.03,
            "{0} ms".format(_fmt_cz(h, 3)),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_title(
        "Latence normalizace + MLP (64, 32) — offline režim\n"
        "(Živý benchmark webkamery MediaPipe přeskočen volbou --no-camera)",
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Čas na 1 snímek (ms)", fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _optional_module_version(module_name):
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "nainstalováno")
    except ImportError:
        return "není nainstalováno"


def _write_metrics_summary(
    summary_path,
    eval_csv_path,
    train_count,
    eval_counts,
    eval_resolutions,
    param_count,
    loss_curve,
    eval_report,
    naive_report,
    sweep_rows,
    comparison_rows,
    bench,
    window_size,
):
    import sklearn

    cpu_name = detect_cpu_name()
    py_ver = "{0}.{1}.{2}".format(sys.version_info[0], sys.version_info[1], sys.version_info[2])
    mp_ver = _optional_module_version("mediapipe")
    res_str = ", ".join("{0}×{1}".format(w, h) for w, h in eval_resolutions) if eval_resolutions else "neznámé"
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        "# Shrnutí metrik a benchmarku (podklad pro Slide 3 a Slide 7)",
        "",
        "Vygenerováno skriptem `pc/evaluate.py` dne **{0}** nad nezávislou evaluační sadou `{1}`.".format(
            now_str, eval_csv_path.name
        ),
        "",
        "## 1. Testovací prostředí a datasety",
        "",
        "| Položka | Hodnota |",
        "|---|---|",
        "| CPU notebooku / PC | {0} |".format(cpu_name),
        "| Operační systém | {0} {1} |".format(platform.system(), platform.release()),
        "| Python / knihovny | Python `{0}`, `scikit-learn {1}`, `mediapipe {2}` |".format(
            py_ver, sklearn.__version__, mp_ver
        ),
        "| Rozlišení webkamery v evaluaci | {0} |".format(res_str),
        "| Trénovací sada (`pc/gestures.csv`) | {0} vzorků (Kaggle dataset, deduplikováno SHA-256 + zrcadlení) |".format(
            train_count
        ),
        "| Nezávislá evaluační sada (`pc/eval_gestures.csv`) | **{0} vzorků** (živá webkamera, cross-subject) |".format(
            sum(eval_counts)
        ),
        "| Model MLP (`pc/gesture_model.joblib`) | `63 → 64 → 32 → 5`, **{0} parametrů**, konvergence za **{1} epoch** (finální ztráta `{2}`) |".format(
            "{0:,}".format(param_count).replace(",", " "),
            len(loss_curve),
            _fmt_cz(loss_curve[-1], 6),
        ),
        "",
        "### Počty vzorků podle tříd v `pc/eval_gestures.csv`",
        "",
        "| ID | Třída | České označení | Počet vzorků |",
        "|---:|---|---|---:|",
    ]
    for idx, name in enumerate(LABELS):
        lines.append("| `{0}` | `{1}` | {2} | {3} |".format(idx, name, CZECH_LABELS[idx], eval_counts[idx]))

    lines.extend(
        [
            "",
            "## 2. Cross-subject evaluace nasazeného MLP (64, 32)",
            "",
            "| Režim predikce | Přesnost (Accuracy) | Macro F1 | Weighted F1 | Odmítnuto prahem (→ STOP) |",
            "|---|---:|---:|---:|---:|",
            "| Surový výstup (`argmax`) | **{0} %** | **{1}** | {2} | — |".format(
                _fmt_cz(eval_report["raw"]["accuracy"] * 100.0, 2),
                _fmt_cz(eval_report["raw"]["macro_f1"], 3),
                _fmt_cz(eval_report["raw"]["weighted_f1"], 3),
            ),
            "| Produkční práh (`confidence > {0}` → jinak `STOP`) | **{1} %** | **{2}** | {3} | {4} % |".format(
                _fmt_cz(eval_report["threshold"], 1),
                _fmt_cz(eval_report["thresholded"]["accuracy"] * 100.0, 2),
                _fmt_cz(eval_report["thresholded"]["macro_f1"], 3),
                _fmt_cz(eval_report["thresholded"]["weighted_f1"], 3),
                _fmt_cz(eval_report["overall_rejected_pct"], 1),
            ),
            "",
            "### Detailní metriky po třídách (surový `argmax` + podíl odmítnutých prahem `{0}`)".format(
                _fmt_cz(eval_report["threshold"], 1)
            ),
            "",
            "| Třída | Počet | Precision | Recall | F1-score | Prům. jistota | Odmítnuto (≤ {0}) |".format(
                _fmt_cz(eval_report["threshold"], 1)
            ),
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in eval_report["raw"]["per_class"]:
        lines.append(
            "| `{0}` ({1}) | {2} | {3} | {4} | {5} | {6} | {7} % |".format(
                item["label"],
                item["czech_label"],
                item["support"],
                _fmt_cz(item["precision"], 3),
                _fmt_cz(item["recall"], 3),
                _fmt_cz(item["f1"], 3),
                _fmt_cz(item["mean_confidence"], 3),
                _fmt_cz(item["rejected_pct"], 1),
            )
        )

    lines.extend(
        [
            "",
            "## 3. Vliv prahu jistoty `--confidence` a normalizace poměru stran",
            "",
            "### Sweep prahu `--confidence` na nezávislé webkameře",
            "",
            "| Práh `confidence` | Provozní přesnost | Macro F1 | Odmítnuto celkem | Odmítnuto u pohybových gest | Chybný pohyb (false motion) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sweep_rows:
        lines.append(
            "| `{0}` | {1} % | {2} | {3} % | {4} % | {5} % |".format(
                _fmt_cz(row["threshold"], 1),
                _fmt_cz(row["accuracy"] * 100.0, 2),
                _fmt_cz(row["macro_f1"], 3),
                _fmt_cz(row["overall_rejected_pct"], 1),
                _fmt_cz(row["movement_rejected_pct"], 1),
                _fmt_cz(row["false_motion_pct"], 2),
            )
        )

    lines.extend(
        [
            "",
            "### Ablační test normalizace při inferenci (totožné snímky z `pc/eval_gestures.csv`)",
            "",
            "| Normalizace při inferenci | Přesnost (`argmax`) | Macro F1 (`argmax`) | Přesnost (`> {0}`) |".format(
                _fmt_cz(eval_report["threshold"], 1)
            ),
            "|---|---:|---:|---:|",
            "| **Izotropní `pc.landmarks.normalize_landmarks` (s `(w, h)`)** | **{0} %** | **{1}** | **{2} %** |".format(
                _fmt_cz(eval_report["raw"]["accuracy"] * 100.0, 2),
                _fmt_cz(eval_report["raw"]["macro_f1"], 3),
                _fmt_cz(eval_report["thresholded"]["accuracy"] * 100.0, 2),
            ),
            "| Naivní `max(abs)` bez korekce `(w, h)` | {0} % | {1} | {2} % |".format(
                _fmt_cz(naive_report["raw"]["accuracy"] * 100.0, 2),
                _fmt_cz(naive_report["raw"]["macro_f1"], 3),
                _fmt_cz(naive_report["thresholded"]["accuracy"] * 100.0, 2),
            ),
            "",
            "## 4. Srovnání klasifikátorů (`pc/gestures.csv` → `pc/eval_gestures.csv`)",
            "",
            "| Klasifikátor | 5-fold CV Acc | Webkamera Acc (`argmax`) | Webkamera Macro F1 | Webkamera Acc (`> {0}`) | Latence 1 snímku průměr / p95 (ms) |".format(
                _fmt_cz(eval_report["threshold"], 1)
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in comparison_rows:
        prefix = "**" if row["is_deployed"] else ""
        suffix = "**" if row["is_deployed"] else ""
        lines.append(
            "| {0}{1}{2} | {3} % | {0}{4} %{2} | {0}{5}{2} | {6} % | {7} / {8} ms |".format(
                prefix,
                row["name"],
                suffix,
                _fmt_cz(row["cv_accuracy"] * 100.0, 2),
                _fmt_cz(row["eval_accuracy_raw"] * 100.0, 2),
                _fmt_cz(row["eval_macro_f1_raw"], 3),
                _fmt_cz(row["eval_accuracy_thr"] * 100.0, 2),
                _fmt_cz(row["latency_ms"]["mean"], 3),
                _fmt_cz(row["latency_ms"]["p95"], 3),
            )
        )

    lines.extend(["", "## 5. Benchmark latence, FPS a časového rozpočtu", ""])
    if bench["mode"] == "webcam":
        mp_p = bench["mediapipe_primary_ms"]
        cls_s = bench["classifier_ms"]
        tot_s = bench["total_pipeline_ms"]
        frames_needed, smooth_ref_30 = compute_smoothing_delay_ms(30.0, window_size=window_size)
        smooth_actual = (
            compute_smoothing_delay_ms(bench["wall_fps"], window_size=window_size)[1]
            if bench["wall_fps"]
            else None
        )
        cam_res = (
            "{0}×{1}".format(bench["resolution"][0], bench["resolution"][1])
            if bench["resolution"]
            else "neznámé"
        )
        lines.extend(
            [
                "- Měřeno na živé webkameře ({0}): **{1} snímků** (s detekovanou rukou: **{2}**, bez ruky: **{3}**).".format(
                    cam_res, bench["frames_total"], bench["frames_with_hand"], bench["frames_without_hand"]
                ),
                "",
                "| Fáze pipeline na PC | Průměr (ms) | Medián (ms) | p95 (ms) |",
                "|---|---:|---:|---:|",
                "| MediaPipe Hands (`cvtColor` + `hands.process`) | {0} | {1} | {2} |".format(
                    _fmt_cz(mp_p["mean"], 2), _fmt_cz(mp_p["median"], 2), _fmt_cz(mp_p["p95"], 2)
                ),
                "| Normalizace + `MLP.predict_proba` | {0} | {1} | {2} |".format(
                    _fmt_cz(cls_s["mean"], 3), _fmt_cz(cls_s["median"], 3), _fmt_cz(cls_s["p95"], 3)
                ),
                "| **Celkové ML zpracování 1 snímku** | **{0}** | **{1}** | **{2}** |".format(
                    _fmt_cz(tot_s["mean"], 2), _fmt_cz(tot_s["median"], 2), _fmt_cz(tot_s["p95"], 2)
                ),
                "",
                "- **Naměřené FPS smyčky webkamery:** **{0} FPS** (teoretické maximum čisté ML pipeline: **{1} FPS**).".format(
                    _fmt_cz(bench["wall_fps"], 1), _fmt_cz(bench["max_pipeline_fps"], 1)
                ),
                "- **Zpoždění vyhlazování majority-vote (`window={0}`):** pro změnu stavu jsou potřeba **{1} snímky** → **{2} ms** při naměřeném FPS (referenčně **{3} ms** při 30 FPS).".format(
                    window_size, frames_needed, _fmt_cz(smooth_actual, 1), _fmt_cz(smooth_ref_30, 1)
                ),
                "- **Bezpečnostní rezerva vůči UDP watchdogu (500 ms):** heartbeat se posílá každých 100 ms, ML zpracování zabere jen **{0} %** 33,3ms snímkového rozpočtu při 30 FPS.".format(
                    _fmt_cz(((tot_s["mean"] or 0.0) / 33.333) * 100.0, 1)
                ),
            ]
        )
        if bench["frames_with_hand"] > 0 and bench["frames_without_hand"] > 0:
            lines.append(
                "- *Poznámka k tracking režimu MediaPipe:* průměrná latence s rukou v záběru byla **{0} ms**, bez ruky (plný BlazePalm detektor) **{1} ms**.".format(
                    _fmt_cz(bench["mediapipe_with_hand_ms"]["mean"], 2),
                    _fmt_cz(bench["mediapipe_without_hand_ms"]["mean"], 2),
                )
            )
    else:
        cls_s = bench["classifier_ms"]
        frames_needed, smooth_ref_30 = compute_smoothing_delay_ms(30.0, window_size=window_size)
        lines.extend(
            [
                "- Spuštěno v **offline režimu (`--no-camera`)** — latence živé webkamery / MediaPipe nebyla měřena.",
                "- Normalizace + `MLP.predict_proba` (1 snímek): průměr **{0} ms**, medián **{1} ms**, p95 **{2} ms**.".format(
                    _fmt_cz(cls_s["mean"], 3), _fmt_cz(cls_s["median"], 3), _fmt_cz(cls_s["p95"], 3)
                ),
                "- Analytické zpoždění majority-vote (`window={0}`, {1} snímky): **{2} ms** při 30 FPS.".format(
                    window_size, frames_needed, _fmt_cz(smooth_ref_30, 1)
                ),
            ]
        )

    lines.extend(
        [
            "",
            "## 6. Vygenerované grafy pro prezentaci (`docs/figures/`)",
            "",
            "1. `docs/figures/confusion_matrix_webcam.png` – matice záměn (surový `argmax` vs. produkční práh `> {0}` → `STOP`).".format(
                _fmt_cz(eval_report["threshold"], 1)
            ),
            "2. `docs/figures/model_comparison.png` – porovnání přesnosti, Macro F1 a inferenční latence 4 klasifikátorů.",
            "3. `docs/figures/mlp_loss_curve.png` – křivka konvergence `MLPClassifier(64, 32)` během trénování.",
            "4. `docs/figures/latency_breakdown.png` – rozpad latence na PC, dosažené FPS a časový rozpočet vůči 500ms watchdogu.",
            "",
        ]
    )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def _unit_interval(value):
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("Value must be between 0.0 and 1.0.")
    return parsed


def _non_negative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Value must be >= 0.")
    return parsed


def _positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Value must be >= 1.")
    return parsed


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate gesture_model.joblib on an independent webcam dataset and generate Slide 7 charts."
    )
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV, help="Training gestures.csv path")
    parser.add_argument("--eval-csv", type=Path, default=DEFAULT_EVAL_CSV, help="Independent raw eval_gestures.csv path")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Fitted joblib MLP model path")
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR, help="Output directory for PNG charts")
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH, help="Output Markdown report path")
    parser.add_argument("--confidence", type=_unit_interval, default=0.8, help="Production confidence threshold (default: 0.8)")
    parser.add_argument("--window", type=_positive_int, default=7, help="Majority-vote smoothing window (default: 7)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index for latency benchmark (default: 0)")
    parser.add_argument(
        "--benchmark-frames",
        type=_non_negative_int,
        default=200,
        help="Number of live webcam frames to time (0 skips webcam benchmark; default: 200)",
    )
    parser.add_argument(
        "--warmup-frames",
        type=_non_negative_int,
        default=10,
        help="Number of untimed warmup frames before live webcam benchmark (default: 10)",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Skip live webcam benchmark and time only offline normalize + MLP inference",
    )
    parser.add_argument(
        "--no-benchmark-preview",
        action="store_true",
        help="Run webcam latency benchmark without OpenCV preview window",
    )
    return parser.parse_args(argv)


def run_evaluation(arguments):
    _ensure_matplotlib_writable_cache()
    required = ["joblib", "matplotlib", "numpy", "sklearn"]
    run_webcam_bench = (not arguments.no_camera) and (arguments.benchmark_frames > 0)
    if run_webcam_bench:
        required.extend(["cv2", "mediapipe"])
    ensure_pc_ml_environment(required_modules=tuple(required))

    import joblib
    import numpy as np

    train_csv = arguments.train_csv.expanduser().resolve()
    eval_csv = arguments.eval_csv.expanduser().resolve()
    model_path = arguments.model.expanduser().resolve()
    figures_dir = arguments.figures_dir.expanduser().resolve()
    summary_path = arguments.summary_path.expanduser().resolve()

    if not train_csv.is_file():
        raise FileNotFoundError("Training CSV not found: {0}".format(train_csv))
    if not eval_csv.is_file():
        raise FileNotFoundError(
            "Evaluation CSV not found: {0}\nFirst collect independent samples with: python pc/collect_eval.py".format(
                eval_csv
            )
        )
    if not model_path.is_file():
        raise FileNotFoundError("Trained model not found: {0}".format(model_path))

    train_data = np.loadtxt(train_csv, delimiter=",", skiprows=1)
    y_train = train_data[:, 0].astype(int)
    groups_train = train_data[:, 1].astype(int)
    X_train = train_data[:, 2:].astype(np.float32)

    eval_rows = load_existing_eval_rows(eval_csv)
    if not eval_rows:
        raise ValueError("Evaluation CSV contains zero samples: {0}".format(eval_csv))

    eval_counts = count_rows_by_label(eval_rows)
    X_eval_iso, X_eval_naive, y_eval, eval_resolutions = _load_eval_features(eval_rows)

    deployed_mlp = joblib.load(model_path)
    param_count = count_mlp_parameters(deployed_mlp)

    if hasattr(deployed_mlp, "loss_curve_") and len(deployed_mlp.loss_curve_) > 0:
        loss_curve = [float(v) for v in deployed_mlp.loss_curve_]
    else:
        ref_mlp = build_classifier()
        ref_mlp.fit(X_train, y_train)
        loss_curve = [float(v) for v in ref_mlp.loss_curve_]

    iso_probs = deployed_mlp.predict_proba(X_eval_iso)
    naive_probs = deployed_mlp.predict_proba(X_eval_naive)
    eval_report = _evaluate_predictions(y_eval, iso_probs, threshold=arguments.confidence)
    naive_report = _evaluate_predictions(y_eval, naive_probs, threshold=arguments.confidence)
    sweep_rows = _run_threshold_sweep(y_eval, iso_probs, thresholds=DEFAULT_THRESHOLDS)

    print("Spoustim srovnani 4 klasifikatoru (5-fold CV + nezavisla webkamera)...")
    comparison_rows = _compare_classifiers(
        X_train,
        y_train,
        groups_train,
        X_eval_iso,
        y_eval,
        deployed_mlp,
        threshold=arguments.confidence,
    )

    if run_webcam_bench:
        bench = _benchmark_live_webcam(
            deployed_mlp,
            eval_rows,
            camera_index=arguments.camera,
            num_frames=arguments.benchmark_frames,
            warmup_frames=arguments.warmup_frames,
            show_preview=not arguments.no_benchmark_preview,
        )
    else:
        bench = _benchmark_offline_classifier(deployed_mlp, eval_rows)

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt = _configure_matplotlib()
    _plot_confusion_matrices(plt, eval_report, figures_dir / "confusion_matrix_webcam.png")
    _plot_model_comparison(plt, comparison_rows, figures_dir / "model_comparison.png")
    _plot_mlp_loss_curve(plt, loss_curve, param_count, figures_dir / "mlp_loss_curve.png")
    _plot_latency_breakdown(plt, bench, arguments.window, figures_dir / "latency_breakdown.png")

    _write_metrics_summary(
        summary_path=summary_path,
        eval_csv_path=eval_csv,
        train_count=len(y_train),
        eval_counts=eval_counts,
        eval_resolutions=eval_resolutions,
        param_count=param_count,
        loss_curve=loss_curve,
        eval_report=eval_report,
        naive_report=naive_report,
        sweep_rows=sweep_rows,
        comparison_rows=comparison_rows,
        bench=bench,
        window_size=arguments.window,
    )

    print("\n=== Evaluace dokoncena ===")
    print("Vzorku v eval_gestures.csv: {0} ({1})".format(len(eval_rows), eval_counts))
    print(
        "MLP (64, 32) | argmax acc={0:.2f}% (F1={1:.3f}) | prah >{2:.1f} acc={3:.2f}% (F1={4:.3f}, odmitnuto={5:.1f}%)".format(
            eval_report["raw"]["accuracy"] * 100.0,
            eval_report["raw"]["macro_f1"],
            eval_report["threshold"],
            eval_report["thresholded"]["accuracy"] * 100.0,
            eval_report["thresholded"]["macro_f1"],
            eval_report["overall_rejected_pct"],
        )
    )
    print(
        "Ablace normalizace | izotropni={0:.2f}% vs naivni bez (w,h)={1:.2f}%".format(
            eval_report["raw"]["accuracy"] * 100.0,
            naive_report["raw"]["accuracy"] * 100.0,
        )
    )
    if bench["mode"] == "webcam":
        print(
            "Latence PC | MediaPipe={0:.2f} ms | MLP={1:.3f} ms | celkem={2:.2f} ms | kamera={3:.1f} FPS".format(
                bench["mediapipe_primary_ms"]["mean"] or 0.0,
                bench["classifier_ms"]["mean"] or 0.0,
                bench["total_pipeline_ms"]["mean"] or 0.0,
                bench["wall_fps"] or 0.0,
            )
        )
    print("Grafy ulozeny do: {0}".format(figures_dir))
    print("Report ulozen do: {0}".format(summary_path))
    return 0


def main(argv=None):
    arguments = parse_arguments(argv)
    return run_evaluation(arguments)


if __name__ == "__main__":
    sys.exit(main())
