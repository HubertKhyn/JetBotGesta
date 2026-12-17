#!/usr/bin/env python3
"""Train the gesture MLP classifier and evaluate with grouped 5-fold CV."""

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pc.env_check import ensure_pc_ml_environment  # noqa: E402

CSV_PATH = _SCRIPT_DIR / "gestures.csv"
MODEL_PATH = _SCRIPT_DIR / "gesture_model.joblib"
LABELS = ("forward", "backward", "left", "right", "none")


def build_classifier():
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)


def main():
    ensure_pc_ml_environment(required_modules=("joblib", "numpy", "sklearn"))
    import joblib
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

    data = np.loadtxt(CSV_PATH, delimiter=",", skiprows=1)
    y = data[:, 0].astype(int)
    groups = data[:, 1].astype(int)
    X = data[:, 2:]

    cv = StratifiedGroupKFold(n_splits=5)
    oof_probs = cross_val_predict(
        build_classifier(),
        X,
        y,
        groups=groups,
        cv=cv,
        method="predict_proba",
    )
    oof_preds = oof_probs.argmax(axis=1)
    oof_max_prob = oof_probs.max(axis=1)

    print("=== Grouped 5-fold CV confusion matrix (rows=true, cols=pred) ===")
    print("Order:", ", ".join(LABELS))
    print(confusion_matrix(y, oof_preds))
    print("\n=== Grouped 5-fold CV classification report ===")
    print(classification_report(y, oof_preds, target_names=LABELS, digits=3))
    print("=== Out-of-fold confidence diagnostics ===")
    for idx, name in enumerate(LABELS):
        mask = y == idx
        low_conf = (oof_max_prob[mask] <= 0.8).mean() * 100.0
        to_none = (oof_preds[mask] == 4).mean() * 100.0
        print(
            "  {0:8s}: n={1:3d}, mean_conf={2:.3f}, <=0.8={3:4.1f}%, pred_none={4:4.1f}%".format(
                name, int(mask.sum()), float(oof_max_prob[mask].mean()), low_conf, to_none
            )
        )

    clf = build_classifier()
    clf.fit(X, y)
    joblib.dump(clf, MODEL_PATH)
    print("\nSaved model to {0}".format(MODEL_PATH))


if __name__ == "__main__":
    main()
