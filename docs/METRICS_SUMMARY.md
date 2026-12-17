# Shrnutí metrik a benchmarku (podklad pro Slide 3 a Slide 7)

Vygenerováno skriptem `pc/evaluate.py` dne **2026-12-17 16:57** nad nezávislou evaluační sadou `eval_gestures.csv`.

## 1. Testovací prostředí a datasety

| Položka | Hodnota |
|---|---|
| CPU notebooku / PC | 13th Gen Intel(R) Core(TM) i7-13650HX |
| Operační systém | Linux 7.3.4-1-cachyos |
| Python / knihovny | Python `3.12.14`, `scikit-learn 1.9.1`, `mediapipe 0.10.21` |
| Rozlišení webkamery v evaluaci | 640×480 |
| Trénovací sada (`pc/gestures.csv`) | 1944 vzorků (Kaggle dataset, deduplikováno SHA-256 + zrcadlení) |
| Nezávislá evaluační sada (`pc/eval_gestures.csv`) | **200 vzorků** (živá webkamera, cross-subject) |
| Model MLP (`pc/gesture_model.joblib`) | `63 → 64 → 32 → 5`, **6 341 parametrů**, konvergence za **197 epoch** (finální ztráta `0,002191`) |

### Počty vzorků podle tříd v `pc/eval_gestures.csv`

| ID | Třída | České označení | Počet vzorků |
|---:|---|---|---:|
| `0` | `forward` | Vpřed | 40 |
| `1` | `backward` | Vzad | 40 |
| `2` | `left` | Vlevo | 40 |
| `3` | `right` | Vpravo | 40 |
| `4` | `none` | Stop / Jiné | 40 |

## 2. Cross-subject evaluace nasazeného MLP (64, 32)

| Režim predikce | Přesnost (Accuracy) | Macro F1 | Weighted F1 | Odmítnuto prahem (→ STOP) |
|---|---:|---:|---:|---:|
| Surový výstup (`argmax`) | **82,50 %** | **0,830** | 0,830 | — |
| Produkční práh (`confidence > 0,8` → jinak `STOP`) | **78,50 %** | **0,795** | 0,795 | 18,0 % |

### Detailní metriky po třídách (surový `argmax` + podíl odmítnutých prahem `0,8`)

| Třída | Počet | Precision | Recall | F1-score | Prům. jistota | Odmítnuto (≤ 0,8) |
|---|---:|---:|---:|---:|---:|---:|
| `forward` (Vpřed) | 40 | 0,870 | 1,000 | 0,930 | 1,000 | 0,0 % |
| `backward` (Vzad) | 40 | 0,970 | 0,800 | 0,877 | 0,930 | 17,5 % |
| `left` (Vlevo) | 40 | 1,000 | 0,900 | 0,947 | 0,925 | 12,5 % |
| `right` (Vpravo) | 40 | 0,829 | 0,725 | 0,773 | 0,890 | 27,5 % |
| `none` (Stop / Jiné) | 40 | 0,560 | 0,700 | 0,622 | 0,856 | 32,5 % |

## 3. Vliv prahu jistoty `--confidence` a normalizace poměru stran

### Sweep prahu `--confidence` na nezávislé webkameře

| Práh `confidence` | Provozní přesnost | Macro F1 | Odmítnuto celkem | Odmítnuto u pohybových gest | Chybný pohyb (false motion) |
|---:|---:|---:|---:|---:|---:|
| `0,5` | 83,00 % | 0,836 | 1,5 % | 0,6 % | 5,50 % |
| `0,7` | 81,50 % | 0,824 | 10,0 % | 6,9 % | 3,50 % |
| `0,8` | 78,50 % | 0,795 | 18,0 % | 14,4 % | 3,00 % |
| `0,9` | 76,50 % | 0,776 | 21,5 % | 18,1 % | 2,50 % |

### Ablační test normalizace při inferenci (totožné snímky z `pc/eval_gestures.csv`)

| Normalizace při inferenci | Přesnost (`argmax`) | Macro F1 (`argmax`) | Přesnost (`> 0,8`) |
|---|---:|---:|---:|
| **Izotropní `pc.landmarks.normalize_landmarks` (s `(w, h)`)** | **82,50 %** | **0,830** | **78,50 %** |
| Naivní `max(abs)` bez korekce `(w, h)` | 80,50 % | 0,810 | 77,50 % |

## 4. Srovnání klasifikátorů (`pc/gestures.csv` → `pc/eval_gestures.csv`)

| Klasifikátor | 5-fold CV Acc | Webkamera Acc (`argmax`) | Webkamera Macro F1 | Webkamera Acc (`> 0,8`) | Latence 1 snímku průměr / p95 (ms) |
|---|---:|---:|---:|---:|---:|
| **MLP (64, 32)** | 100,00 % | **82,50 %** | **0,830** | 78,50 % | 0,087 / 0,091 ms |
| SVC (RBF) | 97,94 % | 83,50 % | 0,838 | 68,00 % | 0,585 / 0,625 ms |
| RandomForest (200) | 99,95 % | 72,00 % | 0,725 | 47,00 % | 4,573 / 4,730 ms |
| kNN (k=5) | 99,79 % | 75,00 % | 0,744 | 76,00 % | 0,585 / 0,849 ms |

## 5. Benchmark latence, FPS a časového rozpočtu

- Měřeno na živé webkameře (640×480): **200 snímků** (s detekovanou rukou: **200**, bez ruky: **0**).

| Fáze pipeline na PC | Průměr (ms) | Medián (ms) | p95 (ms) |
|---|---:|---:|---:|
| MediaPipe Hands (`cvtColor` + `hands.process`) | 9,24 | 8,14 | 14,63 |
| Normalizace + `MLP.predict_proba` | 0,313 | 0,293 | 0,434 |
| **Celkové ML zpracování 1 snímku** | **9,55** | **8,45** | **15,02** |

- **Naměřené FPS smyčky webkamery:** **16,6 FPS** (teoretické maximum čisté ML pipeline: **104,7 FPS**).
- **Zpoždění vyhlazování majority-vote (`window=7`):** pro změnu stavu jsou potřeba **4 snímky** → **241,5 ms** při naměřeném FPS (referenčně **133,3 ms** při 30 FPS).
- **Bezpečnostní rezerva vůči UDP watchdogu (500 ms):** heartbeat se posílá každých 100 ms, ML zpracování zabere jen **28,7 %** 33,3ms snímkového rozpočtu při 30 FPS.

## 6. Vygenerované grafy pro prezentaci (`docs/figures/`)

1. `docs/figures/confusion_matrix_webcam.png` – matice záměn (surový `argmax` vs. produkční práh `> 0,8` → `STOP`).
2. `docs/figures/model_comparison.png` – porovnání přesnosti, Macro F1 a inferenční latence 4 klasifikátorů.
3. `docs/figures/mlp_loss_curve.png` – křivka konvergence `MLPClassifier(64, 32)` během trénování.
4. `docs/figures/latency_breakdown.png` – rozpad latence na PC, dosažené FPS a časový rozpočet vůči 500ms watchdogu.
