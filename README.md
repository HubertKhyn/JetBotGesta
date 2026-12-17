# JetBotGesta — Ovládání NVIDIA JetBota gesty rukou

Semestrální projekt do předmětu **Architektura počítačů 2 (UAI/682)**.  
Systém umožňuje bezdrátové ovládání robotického autíčka **NVIDIA JetBot (Jetson Nano)** pomocí gest rukou snímaných webkamerou na PC, se živým **FPV přenosem obrazu z kamery JetBota** a bezpečnostním **UDP watchdogem**.

---

## Architektura systému

Výpočetně náročné zpracování obrazu a inference neuronových sítí probíhá na PC (offloading), zatímco Jetson Nano zajišťuje nízkolatenční příjem příkazů, bezpečnostní fail-safe, řízení motorů a lehký video stream:

```text
+--------------------------------------------------+          +----------------------------------------------------+
|                   PC / Notebook                  |          |            NVIDIA JetBot (Jetson Nano)             |
|                                                  |          |                                                    |
|  Webkamera -> MediaPipe Hands (21 bodů)          |          |  jetbot/receiver.py (--hardware)                   |
|            -> Izotropní normalizace (63 čísel)   |  UDP     |    -> Validace protokolu + zámek relace            |
|            -> MLPClassifier (64, 32)             | :5005    |    -> 500ms Watchdog (výpadek = STOP)              |
|            -> Majority-vote vyhlazení (7 snímků) | =======> |    -> jetbot/controller.py -> jetbot.Robot (I2C)   |
|            -> ARM/DISARM (Space) + 100ms pulse   |          |                                                    |
|                                                  |  HTTP    |  jetbot/camera_stream.py (samostatný proces)       |
|  MjpegStreamReader (vlákno) -> Side-by-side HUD  | <======= |    <- jetbot.Camera (CSI / GStreamer NVMM)         |
+--------------------------------------------------+  :8080   +----------------------------------------------------+
```

---

## 1. Přehled funkcí (Features)

- **Rozpoznávání 5 tříd gest v reálném čase** (4 směry pohybu + neutrální `STOP`) s vyhlazováním majority-vote přes 7 snímků a prahováním jistoty (`--confidence 0.8`).
- **Bezpečný UDP protokol v1 (`common/protocol.py`):**
  - Verzované ASCII JSON pakety (max. 512 B, výchozí port `5005`) s identifikátorem relace (`session`) a rostoucím číslem paketu (`sequence`).
  - Ochrana proti opožděným paketům a převzetí řízení jiným zařízením; příkaz `STOP` má vždy prioritu.
- **Fail-safe watchdog na JetBotovi (`jetbot/receiver.py`):**
  - PC posílá během pohybu periodický heartbeat každých **100 ms**.
  - Při výpadku signálu, pádu PC skriptu nebo ztrátě ruky ze záběru zastaví JetBot motory nejpozději po **500 ms**.
  - Bezpodmínečné `robot.stop()` při startu i ukončení (`Ctrl+C` / `SIGTERM`).
- **Plynulá pomalá rotace na místě a snadná kalibrace:**
  - `LEFT` / `RIGHT` otáčí robotem plynule na místě (`TURN_SPEED = 0.10`), s možností přepsání za běhu přes `--turn-speed` bez úpravy kódu.
- **Bezpečnostní přepínač `ARM / DISARM` na klávesu `Space`:**
  - Náhledové okno startuje v bezpečném režimu **`DISARMED`** (gesta se zobrazují v náhledu, ale neposílá se pohyb).
  - Přepnutí zpět na `DISARMED` okamžitě odešle trojitý `STOP` burst a vyčistí vyhlazovací okno.
- **Živý FPV pohled z kamery JetBota (`jetbot/camera_stream.py` + `--jetbot-camera`):**
  - Běží na JetBotovi jako **samostatný proces** (pád kamery nemůže zablokovat UDP řízení ani watchdog).
  - Na PC běží neblokující MJPEG klient (`MjpegStreamReader`) držící vždy pouze nejnovější snímek (bez hromadění zpoždění), zobrazený side-by-side vedle webkamery v jednom nastavitelném okně (`f` = fullscreen).
- **Volitelné vykreslení MediaPipe kostry ruky:** 21 bodů a spojnic přes `--draw-landmarks` nebo klávesou `l` za běhu.
- **Plný dry-run režim bez robota:** celý UDP řetězec, watchdog i kamera lze testovat lokálně na `127.0.0.1` bez hardwaru (pokryto **57 unit testy**).

### Mapování gest

| ID | Třída | Gesto ruky | Příkaz UDP | Motory (L, P) |
|---:|---|---|---|---|
| `0` | `forward` | Otevřená dlaň (5 prstů) | `FORWARD` (1) | `(0.25, 0.25)` |
| `1` | `backward` | Zavřená pěst (0 prstů) | `BACKWARD` (1) | `(-0.25, -0.25)` |
| `2` | `left` | 1 zvednutý prst (ukazováček, palec schovaný) | `LEFT` (1) | `(-0.10, 0.10)` |
| `3` | `right` | 2 zvednuté prsty („V“) | `RIGHT` (1) | `(0.10, -0.10)` |
| `4` | `none` / bez ruky / jistota ≤ 0,8 | Jiná gesta nebo ruka mimo záběr | `STOP` | `(0.00, 0.00)` |

---

## 2. Instalace a spuštění

### Požadavky
- **PC:** **Python 3.12** (vyžadován CPython `3.11`–`3.12`, v repozitáři připnuto přes `.python-version` na `3.12`; Python `3.13+` není kompatibilní s připnutým `mediapipe==0.10.21` a `numpy==1.26.4`) + webkamera + balíčky z `pc/requirements.txt` (`mediapipe==0.10.21`, `scikit-learn==1.9.1`, `opencv-python`, `numpy`, `joblib`, `matplotlib`).
- **JetBot:** Python 3.6.9 (standardní knihovna stačí pro dry-run; pro `--hardware` a `camera_stream.py` kontejner `jetbot_jupyter` s oficiálním balíčkem NVIDIA `jetbot` a OpenCV).

### Instalace na PC

#### Varianta A — pomocí `uv` (doporučeno, funguje automaticky i na systémech s Pythonem 3.14)
`uv` automaticky přečte soubor `.python-version` (`3.12`) a pokud Python 3.12 v systému chybí, samo si stáhne izolovaný interpret bez zásahu do systémového Pythonu:

```bash
git clone https://github.com/HubertKhyn/JetBotGesta.git
cd JetBotGesta
uv venv .venv
source .venv/bin/activate      # Fish: source .venv/bin/activate.fish | Windows: .venv\Scripts\activate
uv pip install -r pc/requirements.txt
```

#### Varianta B — standardní `venv` + `pip` (vyžaduje již nainstalovaný Python 3.12)
> **Pozor:** Nepoužívej obecné `python3 -m venv .venv`, pokud výchozí `python3` v systému ukazuje na Python `3.13` nebo `3.14` — instalace `mediapipe==0.10.21` a `numpy==1.26.4` v takovém prostředí selže.

```bash
# Linux / macOS:
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r pc/requirements.txt

# Windows (Python Launcher):
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r pc/requirements.txt
```

*(Pokud omylem spustíš `pc/run.py`, `pc/train.py`, `pc/extract_landmarks.py`, `pc/collect_eval.py` nebo `pc/evaluate.py` mimo `.venv` pod nekompatibilním Pythonem, kontrola v `pc/env_check.py` program okamžitě zastaví s návodem na aktivaci `.venv`.)*

### A) Lokální test bez JetBota (Dry-run)

V prvním terminálu spusť simulovaný přijímač (nevyžaduje hardware ani `.venv`):
```bash
python3 jetbot/receiver.py --host 127.0.0.1
```

Ve druhém terminálu **aktivuj `.venv`** a spusť rozpoznávání gest z webkamery:
```bash
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python pc/run.py --host 127.0.0.1 --draw-landmarks
```

### B) Ostrý provoz s fyzickým JetBotem

> **Bezpečnostní upozornění:** UDP protokol není autentizovaný ani šifrovaný — používej jej pouze na důvěryhodné lokální Wi-Fi / hotspotu. Před prvním spuštěním `--hardware` zajisti autíčko proti pádu/nárazu a ověř, že neběží jiný proces ovládající motory nebo kameru.

1. **Na JetBotovi (Jupyter terminál 1 — řízení motorů):**
   ```bash
   python3 /workspace/JetBotGesta/jetbot/receiver.py --hardware
   ```
   *(Volitelně např. `--turn-speed 0.12 --watchdog 0.5` podle tření podlahy.)*

2. **Na JetBotovi (Jupyter terminál 2 — volitelný FPV stream kamery):**
   ```bash
   python3 /workspace/JetBotGesta/jetbot/camera_stream.py
   ```
   *(Kontrola streamu v prohlížeči: `http://<IP_JETBOTA>:8080/`.)*

3. **Na PC (z kořene `JetBotGesta/`, s aktivovaným `.venv`):**
   ```bash
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   python pc/run.py --host <IP_JETBOTA> --jetbot-camera auto --draw-landmarks
   ```

### Ovládání okna na PC a užitečné přepínače

- **`Space`** — přepnutí `DISARMED` ↔ `ARMED` (při disarmu okamžitě pošle 3× `STOP`; vyžaduje fokus okna OpenCV)
- **`l`** — zapnutí/vypnutí vykreslení MediaPipe kostry ruky
- **`f`** — přepnutí fullscreenu (případně `--fullscreen` nebo `--display-scale 1.5`)
- **`q`** — čisté ukončení (odešle 3× `STOP` a zavře kameru)
- Další volby `pc/run.py`: `--camera 0`, `--confidence 0.8`, `--window 7`, `--interval 0.1`, `--armed`, `--no-display`.

### Přetrénování modelu (volitelné)

Trénovací landmarky (`pc/gestures.csv`) i natrénovaný model (`pc/gesture_model.joblib`) jsou součástí repozitáře. Pro opětovné natrénování a 5-fold grupovanou validaci (v aktivovaném `.venv`) stačí:
```bash
python pc/train.py
```
Pokud máš lokálně složku `pc/dataset/<trida>/*.jpg` (v `.gitignore`), lze landmarky znovu vyextrahovat příkazem:
```bash
python pc/extract_landmarks.py
```

### Nezávislá evaluace na živé webkameře a generování grafů

Pro sběr nezávislé testovací sady (surové MediaPipe landmarky bez zásahu do trénovacích dat) a vygenerování grafů pro prezentaci (v aktivovaném `.venv`):
```bash
python pc/collect_eval.py
python pc/evaluate.py --benchmark-frames 200
```
Skript `pc/evaluate.py` uloží 300 DPI grafy v češtině do `docs/figures/` a číselný report do `docs/METRICS_SUMMARY.md` (pro offline běh bez kamery lze použít `--no-camera`).

---

## 3. Použité neuronové sítě a technologie z předmětu (UAI/682)

Projekt prakticky propojuje klíčová témata probíraná v podkladech předmětu (`Lesson_01`–`Lesson_10`):

### A) Dvoustupňová AI pipeline (CNN + MLP)

1. **Extrakce příznaků — MediaPipe Hands (`Lesson_02`, `Lesson_06`):**
   - Předtrénovaná dvoustupňová **konvoluční neuronová síť (CNN)** provozovaná nad **TensorFlow Lite** (na CPU akcelerovaná SIMD delegátem XNNPACK).
   - **Stupeň 1 (BlazePalm):** single-shot detektor dlaně, který v celém obrazu najde oblast ruky (bounding box).
   - **Stupeň 2 (Hand Landmark Model):** CNN regresor, který ze zjištěného výřezu určí **21 2.5D klíčových bodů ruky** `(x, y, z)` (zápěstí a jednotlivé klouby i špičky všech prstů).
   - *Proč tento přístup:* místo klasifikace surových pixelů (stovky tisíc hodnot citlivých na pozadí, barvu kůže a osvětlení) redukujeme obraz na kompaktní **63prvkový geometrický vektor**.

2. **Klasifikace gest — Vícevrstvý perceptron `MLPClassifier` (`Lesson_02`, `Lesson_07`, `Lesson_08`):**
   - Implementováno v `scikit-learn` (`pc/train.py`), plně propojená dopředná síť (**MLP**) o struktuře **`63 → 64 → 32 → 5`** (**6 341 trénovatelných parametrů**).
   - **Aktivační funkce (`Lesson_02`, `Lesson_07`):**
     - Skryté vrstvy používají **`ReLU`** (`max(0, x)` — zavádí nelinearitu, je výpočetně levná a brání mizení gradientu).
     - Výstupní vrstva používá **`Softmax`**, která převádí výstupní skóre na pravděpodobnosti 5 tříd se součtem 1 (umožňuje bezpečnostní práh `--confidence 0.8`).
   - **Učení s učitelem (Supervised Learning) a optimalizace (`Lesson_07`, `Lesson_08`):**
     - Minimalizuje více-třídní **Log Loss (Cross-Entropy)** pomocí adaptivního optimalizátoru **Adam** (`lr_init = 0.001`, kombinuje principy Momenta a RMSProp) s **L2 regularizací** (`alpha = 0.0001`) proti přeučení.
     - Trénink na 1 944 vzorcích zkonvergoval za **197 epoch** na ztrátu `0.002191`.

### B) Příprava dat, prevence overfittingu a shortcut learningu (`Lesson_03`, `Lesson_07`)

- **Čištění dat (deduplikace):** `pc/extract_landmarks.py` počítá SHA-256 otisk každého obrázku a automaticky vyřadil **67 přesných duplikátů** (výsledkem je 1 944 čistých vzorků z 977 unikátních fotek).
- **Augmentace dat:** horizontální zrcadlení (`cv2.flip`) zdvojnásobuje trénovací sadu pro levou i pravou ruku.
- **Řešení chyby poměru stran (Aspect-Ratio Invariance, `pc/landmarks.py`):**
  - MediaPipe vrací `x` normalizované šířkou a `y` výškou obrazu. Původní dataset měl 100 % fotek třídy `left` na výšku (portrait `9:16` / `3:4`), zatímco ostatní třídy a webkamera byly na šířku (`4:3` / `16:9`). Model se tak naučil zkratku (*shortcut learning*) podle poměru stran a `left` na webkameře selhávalo.
  - Sdílená funkce `normalize_landmarks(hand_landmarks, width, height)` převádí body zpět do jednotných čtvercových pixelů `(p.x * w, p.y * h, p.z * w)`, centruje na zápěstí `pts[0]` (translační invariance) a dělí maximální **euklidovskou vzdáleností** od zápěstí (škálová invariance bez zkreslení při náklonu ruky).
- **Validace bez data leakage:** `pc/train.py` používá **`StratifiedGroupKFold(n_splits=5)`** nad sloupcem `group_id`, takže originální snímek a jeho zrcadlová kopie nikdy neskončí odděleně v trénovací a testovací sadě.

### C) Hardware, Edge Computing a rozdělení zátěže (`Lesson_01`, `Lesson_03`, `Lesson_10`)

- **Edge zařízení (NVIDIA Jetson Nano / JetBot):** čtyřjádrové ARM CPU + 128jádrové Maxwell GPU v Docker kontejneru `jetbot_jupyter`. Zajišťuje hardwarové řízení I2C motorů (`Adafruit_MotorHAT`), čtení CSI kamery přes ISP/GStreamer (`nvarguscamerasrc` + paměť `NVMM` + `nvvidconv`) a bezpečnostní 500ms watchdog.
- **Architektura offloading (PC + Edge):** výpočet MediaPipe + MLP běží na CPU notebooku. Pro lehký MLP s 6 341 parametry a MediaPipe TFLite (XNNPACK) je CPU ideální — přesun malých tenzorů přes sběrnici na GPU by přidal vyšší latenci než samotný výpočet.
- **Nasazení na Edge přes Git sparse-checkout:** JetBot má omezenou SD kartu a starší Git (`2.17.1`), proto využívá non-cone sparse-checkout pouze adresářů `/common/**` a `/jetbot/**` s read-only deploy klíčem.

### D) Vyhodnocovací metriky (`Lesson_09`)

- V `pc/train.py` vyhodnocujeme **Accuracy, Precision, Recall, F1-score a Confusion Matrix (matici záměn)** z out-of-fold predikcí (grupovaná 5-fold CV na Kaggle datasetu = `1.000`).
- Na nezávislé cross-subject testovací sadě z živé webkamery (`pc/eval_gestures.csv`, 200 vzorků, 40 na třídu) dosahuje `MLPClassifier(64, 32)` přesnosti **82,5 %** (Macro F1 `0,830`) u surového `argmax` a **78,5 %** při produkčním prahu `> 0,8 → STOP` (kde podíl chybných pohybů *false motion* klesá na **3,0 %** a recall bezpečného `STOP` roste ze 70,0 % na **87,5 %**).
- Celkové ML zpracování jednoho snímku na CPU (Intel Core i7-13650HX) zabere v průměru **9,55 ms** (MediaPipe Hands `9,24 ms` + normalizace a MLP `0,31 ms`, p95 `15,02 ms`; teoretický limit **104,7 FPS**, reálná kamera `16,6 FPS`). Podrobnosti a 300 DPI grafy jsou v `docs/METRICS_SUMMARY.md` a `docs/figures/`.

---

## 4. Struktura repozitáře

```text
JetBotGesta/
├── .gitignore                # Ignorované soubory (.venv, __pycache__, pc/dataset/, .env)
├── .python-version           # Připnutí Pythonu 3.12 pro uv / pyenv na PC
├── pyproject.toml            # Konfigurace linteru Ruff (kompatibilita s Pythonem 3.6 na JetBotovi)
├── common/
│   └── protocol.py           # Verzovaný UDP protokol v1 (validace, serializace JSON)
├── jetbot/
│   ├── controller.py         # Překlad povelů na rychlosti, DryRunDrive a JetBotDrive
│   ├── receiver.py           # UDP přijímač, session lock, 500ms watchdog (--hardware)
│   └── camera_stream.py      # Samostatný MJPEG HTTP server pro FPV kameru (Python 3.6+)
├── pc/
│   ├── env_check.py          # Kontrola verze Pythonu (3.11–3.12) a aktivního .venv
│   ├── landmarks.py          # Sdílená izotropní normalizace 21 MediaPipe bodů
│   ├── extract_landmarks.py  # Extrakce + SHA-256 deduplikace datasetu do CSV
│   ├── train.py              # Trénink MLPClassifier + 5-fold StratifiedGroupKFold
│   ├── collect_eval.py       # Interaktivní sběr nezávislé testovací sady z webkamery
│   ├── evaluate.py           # Cross-subject evaluace, srovnání klasifikátorů, benchmark a grafy
│   ├── sender.py             # Trvalá UDP relace (CommandSender) + testovací CLI
│   ├── run.py                # Živá webkamera, ARM/DISARM (Space), kostra, FPV HUD
│   ├── gestures.csv          # Extrahované a vyčištěné landmarky (1 944 vzorků)
│   ├── eval_gestures.csv     # Nezávislá cross-subject evaluační sada (200 vzorků, surové landmarky)
│   ├── gesture_model.joblib  # Natrénovaný MLPClassifier (scikit-learn 1.9.1)
│   └── requirements.txt      # Připnuté závislosti pro PC prostředí
├── tests/
│   ├── test_protocol.py      # Testy UDP protokolu a validace
│   ├── test_receiver.py      # Testy watchdogu, session locku, JetBotDrive, --turn-speed
│   ├── test_sender.py        # Testy vysílače a auto-stop
│   ├── test_run.py           # Testy vyhlazování, ARM/DISARM, normalizace, env_check a loopbacku
│   ├── test_evaluation.py    # Testy sběru surových landmarků, prahování a pomocných metrik
│   └── test_camera_stream.py # End-to-end testy MJPEG serveru a MjpegStreamReaderu
└── docs/
    ├── METRICS_SUMMARY.md    # Naměřené metriky, srovnání klasifikátorů a benchmark latence
    └── figures/              # 300 DPI české grafy pro prezentaci (4× PNG)
```

---

## 5. Testování a kontrola kvality

Z kořene repozitáře `JetBotGesta/`:

```bash
python3 -m unittest discover -v
uvx ruff check .
```

- **57 unit testů** pokrývá protokol, watchdog, zámek relace, `ARM/DISARM`, invarianci normalizace landmarků (poměr stran, posun, měřítko, 45° natočení), kontrolu PC prostředí (`env_check`), evaluační pipeline (`collect_eval`, prahování, výpočet parametrů a latence), ochranu proti stínění balíčku `jetbot` i end-to-end MJPEG streaming.

---

## 6. Podklad pro prezentaci (`UAI-682-Presentation-Template.pptx`)

| Slide | Téma ze šablony | Co použít z tohoto repozitáře |
|---:|---|---|
| **2** | Cíle semestrálního projektu | Bezdrátové ovládání JetBota gesty rukou s minimálním zpožděním, fail-safe watchdogem a živým FPV náhledem. |
| **3** | Použité neuronové sítě | Dvoustupňová pipeline: MediaPipe Hands (CNN BlazePalm + 2.5D regresor 21 bodů, TFLite) + `MLPClassifier(64, 32)` (6 341 parametrů, ReLU/Softmax, Adam, Cross-Entropy). |
| **4** | Postup implementace | 5krokový chronologický postup vývoje + architektura offloading PC ↔ JetBot. |
| **5** | Data, normalizace a shortcut learning | SHA-256 deduplikace (67 kopií), zrcadlení, `StratifiedGroupKFold`, oprava chyby poměru stran (`pc/landmarks.py`) + screenshot HUDu. |
| **6** | UDP protokol, bezpečnost a FPV přenos | UDP protokol v1 + 500ms watchdog, `ARM/DISARM` (`Space`), oddělený MJPEG FPV stream, sparse-checkout nasazení + fotka JetBota. |
| **7** | Shrnutí a dosažené metriky | Nezávislá cross-subject evaluace (`82,5 %` argmax / `78,5 %` při prahu `> 0,8`, jen `3,0 %` chybných pohybů), `MLP` 6,7–52,6× rychlejší než baseline, ML latence `9,55 ms` (viz `docs/METRICS_SUMMARY.md` a `docs/figures/*.png`). |
| **8** | Živá ukázka vyvinutého řešení | Spuštění `receiver.py --hardware` + `camera_stream.py` + `pc/run.py --jetbot-camera auto --draw-landmarks --fullscreen`; slalom mezi překážkami, promítaný HUD, ukázka `Space` (ARM/DISARM) a 500ms fail-safe watchdogu. |
