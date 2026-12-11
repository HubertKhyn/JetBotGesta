# extract_landmarks.py
import cv2, csv, numpy as np, mediapipe as mp
from pathlib import Path

LABELS = ["forward", "backward", "left", "right", "none"]
hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                 min_detection_confidence=0.5)

def normalize(lm):
    pts = np.array([[p.x, p.y, p.z] for p in lm.landmark])
    pts -= pts[0]
    pts /= np.max(np.abs(pts)) + 1e-6
    return pts.flatten()

with open("gestures.csv", "w", newline="") as f:
    w = csv.writer(f)
    for label_id, name in enumerate(LABELS):
        files = [p for p in Path("dataset", name).glob("*")
                 if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        used = 0
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                continue
            for variant in (img, cv2.flip(img, 1)):   # original + mirrored
                res = hands.process(cv2.cvtColor(variant, cv2.COLOR_BGR2RGB))
                if res.multi_hand_landmarks:
                    w.writerow([label_id] + list(normalize(res.multi_hand_landmarks[0])))
                    used += 1
        print(f"{name}: {len(files)} images -> {used} samples")