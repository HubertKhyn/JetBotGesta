# Zadání úkolu: Nezávislá evaluace modelu a grafy pro Slide 7

Tento dokument je připravený jako zadání pro kolegu (případně pro jeho AI agenta). Celý úkol lze vypracovat a plně otestovat **lokálně na PC s webkamerou, bez fyzického JetBota**.

---

## 1. Kontext projektu a proč je tento úkol důležitý

- **Repozitář:** `JetBotGesta` (větev **`master`**, nikoli `main`).
- **Předmět:** UAI/682 – Architektura počítačů 2 (ovládání NVIDIA JetBota gesty rukou přes UDP + 500ms watchdog).
- **Aktuální stav ML pipeline:**
  - `pc/landmarks.py` – sdílená funkce `normalize_landmarks(hand_landmarks, width, height)` (63 příznaků: izotropní převod `(p.x * w, p.y * h, p.z * w)`, posun zápěstí do počátku, dělení maximální euklidovskou vzdáleností).
  - `pc/extract_landmarks.py` – extrakce MediaPipe landmarků do `pc/gestures.csv` (1 944 čistých vzorků po SHA-256 deduplikaci 67 přesných kopií; hlavička `label,group_id,f0,...,f62`).
  - `pc/train.py` – trénuje `MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)` (**6 341 parametrů**: `63*64 + 64 + 64*32 + 32 + 32*5 + 5`), vyhodnocuje 5-fold `StratifiedGroupKFold` a ukládá `pc/gesture_model.joblib`.
  - `pc/run.py` – živá detekce z webkamery (`--confidence 0.8`, `--window 7` majority vote) a odesílání UDP příkazů přes `pc/sender.py`.
- **Problém pro Slide 7 (*Shrnutí a dosažené metriky neuronových sítí*):**
  - Stávající 5-fold CV na `pc/gestures.csv` dává `1.000` (100 %), protože zdrojový Kaggle dataset obsahuje velmi podobné sekvenční snímky několika málo rukou.
  - Na obhajobě potřebujeme **poctivou cross-subject evaluaci na jiné ruce, jiné webkameře a v jiném světle**, změření **latence / FPS** a srozumitelné **grafy v češtině** pro prezentaci.

---

## 2. Definice tříd a gest (použij přesně tato gesta)

Pořadí tříd odpovídá `LABELS = ("forward", "backward", "left", "right", "none")`:

| ID | Třída | Pohyb JetBota | Gesto ruky |
|---:|---|---|---|
| `0` | `forward` | Jízda vpřed | Otevřená dlaň (5 natažených prstů) |
| `1` | `backward` | Couvání | Zavřená pěst (0 prstů) |
| `2` | `left` | Pomalá rotace vlevo | 1 zvednutý prst (ukazováček, palec schovaný) |
| `3` | `right` | Pomalá rotace vpravo | 2 zvednuté prsty (ukazováček + prostředníček, „V“) |
| `4` | `none` | `STOP` | Jiná neutrální gesta (např. 3 prsty, 4 prsty, uvolněná ruka z boku) |

---

## 3. Nastavení prostředí a hranice proti Git konfliktům

### Prostředí
1. Použij Python 3.12 a nainstaluj závislosti do vlastního `.venv` z `pc/requirements.txt` (připnuté `scikit-learn==1.9.1`, `mediapipe==0.10.21`, `opencv-python`, `matplotlib`, `joblib`, `numpy`).
2. Pokud `joblib.load("pc/gesture_model.joblib")` hlásí nekompatibilitu verze `scikit-learn`, přetrénuj model příkazem `python pc/train.py` (použije verzovaný `pc/gestures.csv`).
3. Pro případný lokální test bez JetBota použij dry-run přijímač:
   ```bash
   # Terminál 1
   python3 jetbot/receiver.py --host 127.0.0.1
   # Terminál 2
   python pc/run.py --host 127.0.0.1
   ```

### Pravidla repozitáře (důležité pro čistý merge)
- **Nesahej na** `jetbot/*`, `common/*`, `pc/sender.py` ani `pc/landmarks.py`.
- **Nepřepisuj** trénovací `pc/gestures.csv` ani `pc/gesture_model.joblib` testovacími vzorky — evaluační sada musí zůstat striktně oddělená (zero leakage).
- **Necommituj surové fotky z webkamery** (ukládej pouze extrahované číselné landmarky v CSV a výsledné grafy PNG).
- **Vždy znovu použij** `from pc.landmarks import normalize_landmarks` — neduplikuj normalizaci.
- Po dokončení musí projít:
  ```bash
  python3 -m unittest discover -v
  uvx ruff check .
  ```
  *(Pozor: `unittest` se spouští i v čistém systémovém Pythonu bez `cv2`/`mediapipe`; případné nové moduly proto při importu nesmí padat bez volitelných knihoven, nebo importuj `cv2`/`mediapipe` až uvnitř funkcí stejně jako v `pc/run.py`.)*

---

## 4. Konkrétní výstupy k implementaci

### A. Skript pro sběr nezávislé testovací sady: `pc/collect_eval.py`
Vytvoř jednoduchý interaktivní skript, který pomocí webkamery nasbírá nezávislou evaluační sadu na ruce kolegy:
- Otevře webkameru (`--camera 0`, horizontální překlopení `cv2.flip(frame, 1)` stejně jako `pc/run.py`) a spustí `mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7)`.
- Umožní pohodlně nahrát alespoň **30–50 snímků pro každou z 5 tříd** (celkem 150–250 vzorků) s drobnými obměnami vzdálenosti od kamery, náklonu ruky a polohy v obraze (ovládání např. klávesami `0`–`4` pro výběr třídy, `Space` pro nahrávání/pauzu, `q` pro ukončení).
- Uloží výstup do **`pc/eval_gestures.csv`** se sloupci:
  - `label` (0–4), `width`, `height`,
  - **surové 63 MediaPipe souřadnice** (`x0,y0,z0,...,x20,y20,z20`) — nikoli až přednormalizované!
  - **Důvod:** uložení surových `(x, y, z)` + `(width, height)` umožní v `pc/evaluate.py` férové **ablační srovnání** na *totožných* snímcích z webkamery (stará buggy normalizace bez korekce poměru stran vs. nová `pc/landmarks.py`).
- V náhledu zobrazuj průběžný počet nasbíraných vzorků za každou třídu.

### B. Evaluační a benchmark skript: `pc/evaluate.py`
Skript vyhodnotí uložený model `pc/gesture_model.joblib` a vygeneruje grafy i číselný report:

1. **Cross-subject evaluace na `pc/eval_gestures.csv`:**
   - Transformuje surové landmarky pomocí `pc.landmarks.normalize_landmarks` a spočítá:
     - Celkovou přesnost (accuracy), macro F1, per-class precision / recall / F1.
     - **Confusion matrix (surový argmax)** i **confusion matrix s produkčním prahováním** (`confidence > 0.8`, jinak `STOP` — přesně jako v `pc/run.py`).
     - Podíl vzorků odmítnutých prahem `0.8` v každé třídě.
2. **Ablační srovnání normalizace (před vs. po opravě poměru stran):**
   - Natrénuje srovnávací model na starém způsobu bez korekce `(w, h)`? *(Poznámka: `pc/gestures.csv` už obsahuje jen opravené landmarky a `pc/dataset/` není v Gitu. Proto ablační srovnání na `pc/eval_gestures.csv` udělej buď: (a) **vliv prahu `--confidence`** (`0.5 / 0.7 / 0.8 / 0.9`) a **vliv `normalize_landmarks` vs. nenormalizované / stará `max(abs)` bez `(w, h)` při inferenci na `pc/eval_gestures.csv`**, nebo (b) **porovnání klasifikátorů** na `pc/gestures.csv` → `pc/eval_gestures.csv`: např. `MLPClassifier(64, 32)` vs. `RandomForestClassifier` vs. `SVC(rbf)` / `KNeighborsClassifier`!)*
   - **Doporučení:** Porovnání **3–4 klasifikátorů na stejném trénovacím `pc/gestures.csv` a stejném reálném testu `pc/eval_gestures.csv`** + analýza prahu `confidence` nevyžaduje původní JPG dataset a pro Slide 7 je mimořádně silné.
3. **Benchmark latence a FPS (`--benchmark-frames 200`):**
   - Změří na živé webkameře (nebo při běhu bez kamery alespoň MLP inferenci na `eval_gestures.csv`):
     - Čas `hands.process(...)` (MediaPipe Hands) v ms: průměr, medián, p95.
     - Čas `normalize_landmarks` + `clf.predict_proba` v ms: průměr, medián, p95.
     - Celkovou latenci zpracování jednoho snímku na PC (ms) a dosažené FPS.
     - Analytický výpočet zpoždění vyhlazování: majority vote přes `window=7` vyžaduje 4 snímky k přepnutí stavu (`4 / FPS` sekund, při 30 FPS ≈ 133 ms).
4. **Křivka konvergence MLP (`loss_curve_`):**
   - Natrénuje referenční `build_classifier()` z `pc/train.py` (`random_state=42`) na `pc/gestures.csv` a vykreslí `clf.loss_curve_` (počet epoch a průběh cross-entropy loss).

### C. Grafy pro Slide 7 (`docs/figures/*.png`) a shrnutí (`docs/METRICS_SUMMARY.md`)
Vygeneruj čisté PNG grafy (minimálně **300 DPI**, velké čitelné popisky pro projektor, **české popisky a nadpisy**, bílé pozadí):
1. `docs/figures/confusion_matrix_webcam.png` – matice záměn na nezávislé webkameře (absolutní počty i procenta; případně vedle sebe surová vs. s prahem `0.8`).
2. `docs/figures/model_comparison.png` – srovnání přesnosti / macro F1 a inferenční latence `MLP(64, 32)` proti 2–3 baseline modelům (`SVM`, `RandomForest`, `kNN`) na reálném testu `eval_gestures.csv`.
3. `docs/figures/mlp_loss_curve.png` – průběh trénovací ztráty (`loss_curve_`) sítě `MLPClassifier(64, 32)`.
4. `docs/figures/latency_breakdown.png` – rozpad latence na PC (MediaPipe Hands vs. normalizace + MLP) v ms a průměrné FPS.
5. `docs/METRICS_SUMMARY.md` – krátká tabulka všech naměřených čísel + poznámky o použitém HW (CPU notebooku, rozlišení webkamery) připravená ke zkopírování na Slide 3 a Slide 7 prezentace.

---

## 5. Kritéria dokončení (Definition of Done)

- [ ] `pc/collect_eval.py` a `pc/evaluate.py` fungují bez ohledu na aktuální pracovní adresář (`pathlib`).
- [ ] `pc/eval_gestures.csv` obsahuje alespoň 30 reálných vzorků na každou z 5 tříd (celkem ≥ 150 vzorků) z kolegovy webkamery.
- [ ] Všechny 4 grafy existují v `docs/figures/` ve čitelném rozlišení (300 DPI, české popisky) a čísla sedí s `docs/METRICS_SUMMARY.md`.
- [ ] `pc/gestures.csv`, `pc/gesture_model.joblib`, `common/*` a `jetbot/*` zůstaly nedotčené.
- [ ] `python3 -m unittest discover -v` prochází na 100 % a `uvx ruff check .` hlásí 0 chyb.
