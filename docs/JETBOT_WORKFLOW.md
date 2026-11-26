# Pracovní postup pro JetBotGesta

## 1. Cílené rozdělení práce

Vývoj a úpravy prováděj primárně v celém repozitáři na PC:

```text
/home/hubert/Documents/skola/archpc2semestralka/JetBotGesta
```

Nadřazený adresář `archpc2semestralka` není Git repozitář. Git příkazy proto
spouštěj uvnitř `JetBotGesta` nebo pomocí `git -C JetBotGesta ...` z jeho
rodičovského adresáře.

Repozitář používá větev **`master`**, ne `main`.

## 2. Kam ukládat soubory

```text
JetBotGesta/
├── jetbot/       zdrojový kód spouštěný na JetBotovi (.py)
├── common/       sdílený síťový protokol a datové typy
├── pc/           webkamera, rozpoznávání gest a odesílání povelů
├── notebooks/    experimentální Jupyter notebooky
├── tests/        testy bez pohybu motorů
└── docs/         dokumentace
```

Nevytvářej experimentální notebook přímo v `jetbot/`. Tento adresář je určen
pro Python moduly potřebné při běhu robota. Notebook pro vývoj rozpoznávání
gest na PC patří do `notebooks/`.

Navrhovaná budoucí struktura:

```text
jetbot/receiver.py       přijímač síťových povelů
jetbot/controller.py     převod povelu na pohyb robota a fail-safe
common/protocol.py       společná definice povelů, například STOP
pc/camera.py             zpracování obrazu z webkamery
pc/sender.py             odesílání rozpoznaných gest JetBotovi
notebooks/gestures.ipynb experimenty s rozpoznáváním na PC
```

Nejdřív implementuj přenos jednoduchého povelu a jeho přijetí JetBotem **bez
aktivace motorů**. Teprve po ověření komunikace přidávej fail-safe a ovládání
motorů.

## 3. Aktuální stav

Na PC je dostupný celý repozitář. Na JetBotovi je přes SSH checkout:

```bash
/home/jetbot/JetBotGesta
```

Jeho pracovní strom má kvůli non-cone sparse-checkoutu kromě `.git/` pouze:

```text
jetbot/
common/
```

V těchto adresářích původně byly jen zástupné soubory `idk.txt`, nikoli hotová
implementace. Před jejich odstraněním ověř, že se jejich účel nezměnil.

Na JetBotovi dostupné viditelné složky jsou záměrně omezené. `pc/`,
`notebooks/`, `tests/`, `docs/` a kořenové soubory se po `git pull` do jeho
pracovního stromu automaticky **nerozbalí**. Zůstávají ale v Git repozitáři.

Původní vzory `/*`, `!/*/`, `/jetbot/`, `/common/` po přidání `.gitignore` a
`pyproject.toml` neočekávaně ponechaly tyto kořenové soubory rozbalené.
V izolovaném checkoutu s Gitem 2.17.1 byly ověřeny funkční non-cone vzory:

```gitignore
/common/**
/jetbot/**
```

Vyloučení konkrétního adresáře pomocí `!/docs/` společně s `/*` mělo opačný
efekt a právě `docs/` vybralo. Proto vzory explicitně uvádějí pouze požadované
soubory. Při opravě byly po kontrole čistého stavu z pohledu pracovního stromu
odebrány trackované soubory mimo výběr pomocí `git read-tree --reset -u HEAD`,
nikoli `git reset --hard` ani `git clean -fd`. Při dalších pokusech o změnu
pravidel nejdřív ověř jejich výsledek v dočasném checkoutu; změna textu vzorů
nemusí sama odstranit předchozí položky indexu z pracovního stromu.

> **Důsledek pro tento dokument:** `docs/JETBOT_WORKFLOW.md` bude po commitu a
> push dostupný na PC a v Git historii JetBota, ne jako běžný soubor v jeho
> sparse pracovním stromu.

## 4. Práce na PC a odeslání změn

Použij terminál v kořeni repozitáře:

```bash
cd /home/hubert/Documents/skola/archpc2semestralka/JetBotGesta
git status --short --branch
git pull --ff-only origin master
```

Vytvoř nebo uprav požadovaný soubor, například `jetbot/receiver.py`. Než zvolíš
název, zkontroluj, zda už neexistuje.

```bash
git status
git diff
git add jetbot/receiver.py
git commit -m "Add JetBot command receiver"
git push origin master
git status --short --branch
```

Používej adresář odpovídající skutečně vytvořenému souboru; ukázkový název
`receiver.py` je pouze doporučený první modul.

**Autentizace na PC je samostatná od JetBota.** JetBot používá read-only
deploy key. Nepoužívej tento klíč pro push z PC a nekopíruj jeho soukromou
část z JetBota. Pokud `git push` selže kvůli autentizaci, je potřeba nastavit
přístup k GitHubu na PC. Token, heslo ani privátní klíč nepřidávej do
repozitáře a neposílej je v chatu.

Po push zkontroluj v prohlížeči, že je commit na GitHubu repozitáře
`HubertKhyn/JetBotGesta` ve větvi `master`.

## 5. Stažení změn na JetBota

Připoj se přes SSH jako uživatel `jetbot` na `10.251.168.130`. Přihlašovací
heslo použij jen k přihlášení; neukládej ho do repozitáře ani dokumentace.

Na JetBotovi spusť:

```bash
cd /home/jetbot/JetBotGesta
git status --short --branch
```

Pokud příkaz vypíše nějaké lokálně změněné soubory, **neprováděj ještě pull**
a nejprve zjisti jejich původ. Nemazat změny pomocí `git reset --hard` nebo
`git clean -fd` bez ověření a souhlasu.

Při čistém pracovním stromu pokračuj:

```bash
git pull --ff-only origin master
git status --short --branch
find . -mindepth 1 -maxdepth 1 -not -name .git -printf '%f\n' | sort
find jetbot common -maxdepth 2 -type f -print | sort
```

Očekávané kořenové položky jsou `common` a `jetbot` (a nezobrazené `.git`).
Po push a pull se nový soubor z `jetbot/` nebo `common/` musí objevit i v
těchto adresářích na JetBotovi.

Kdyby Git oznámil, že pull není fast-forward, zastav a zjisti rozdíl mezi
lokální a vzdálenou větví. Nevynucuj přepsání historie.

Při zjišťování stavu můžeš použít i:

```bash
git config --get core.sshCommand
git config --get core.sparseCheckout
git log -1 --oneline --decorate
```

## 6. Důležitý rozdíl mezi SSH a Jupyterem

Jupyter je dostupný na `http://10.251.168.130:8888`. Jeho Contents API ukazovalo
kořen `/workspace/` a spouštělo se pod uživatelem `root`.

SSH používá uživatele `jetbot` a adresář `/home/jetbot`. Checkout
`/home/jetbot/JetBotGesta` **není zatím prokazatelně viditelný v Jupyteru** a
sdílení těchto adresářů nebylo ověřeno. Po `git pull` proto nečekej automaticky
nové soubory v Jupyter rozhraní.

Před úpravou přes Jupyter Contents API:

1. zkontroluj aktuální kořen `/workspace/`;
2. najdi skutečnou cestu `JetBotGesta/...`, pokud tam checkout existuje;
3. pokud tam není, ověř mount/sdílení mezi kontejnerem Jupyteru a SSH
   prostředím; nevytvářej druhý nezávislý checkout nepozorovaně;
4. pro Git a shell na hostiteli používej SSH, nikoli nefunkční nebo
   neověřitelný Jupyter terminál.

Jupyter heslo se neukládá do dokumentace ani do repozitáře. HTTP Basic zde
stačil jen na čtení verze `/api`; pro chráněná data bylo použito formulářové
přihlášení se session cookie a `_xsrf`. Token nesmí být zaměněn za heslo.

## 7. Kdy použít Jupyter notebook

- **Rozpoznávání gest z webkamery na PC:** vytvoř notebook v `notebooks/`.
  Při aktuálním sparse-checkoutu se na JetBotovi neobjeví v pracovním stromu.
  To je správné, pokud jej JetBot nemá spouštět.
- **Skutečné spouštění notebooku v Jupyteru JetBota:** nejprve ověř dostupnost
  checkoutu v Jupyter kontejneru, potom podle potřeby povol konkrétní cestu
  `notebooks/...` ve sparse-checkoutu. Neměň konfiguraci naslepo na cone režim.
- **Běžné řízení robota:** preferuj reprodukovatelný `.py` modul v `jetbot/`,
  nikoli dlouhý notebook v tomto adresáři.

Existence `.ipynb` v Git repozitáři neznamená, že se notebook spustil. Ukládání
přes Git nebo Contents API je nutné odlišovat od spuštění buněk.

## 8. Bezpečnost a závislosti

Původní adresář `/home/jetbot/jetbot` je samostatný repozitář NVIDIA JetBot.
Nepřepisuj jej projektovým `JetBotGesta/jetbot` a nepřebírej automaticky jeho
původní nebo ruční úpravy za své. Obsahoval už změněné ukázkové notebooky
`basic_motion.ipynb` a `teleoperation.ipynb`; tyto změny se nemají mazat.

Import systémového/balíčkového `jetbot`, například `jetbot.Robot`, dosud nebyl
v cílovém prostředí ověřen. Samotná existence adresáře nebo Git repozitáře
nedokazuje instalovaný Python balíček.

Nezasahuj do systémových služeb, kamery, motorů a původních ukázkových notebooků
bez samostatného zadání. Při prvním testu používej simulovaný výstup povelů.
Reálný pohyb motorů testuj jen po výslovném souhlasu, s autíčkem
zabezpečeným proti najetí a s možností okamžitého zastavení.

## 9. Kontrolní seznam prvního kroku

- [ ] Na PC zkontrolovat `git status` a provést `git pull --ff-only origin master`.
- [ ] Vytvořit první skutečný modul v `jetbot/`, zatím bez pohybu motorů.
- [ ] Přidat odpovídající sdílený protokol do `common/`, pokud je potřeba.
- [ ] Otestovat kód na PC bez ovládání fyzického robota.
- [ ] Commitnout a pushnout z vlastního GitHub účtu na PC.
- [ ] Na JetBotovi ověřit čistý stav a provést `git pull --ff-only origin master`.
- [ ] Ověřit viditelný soubor v `~/JetBotGesta/jetbot/`.
- [ ] Samostatně ověřit, zda a kde je stejný repozitář dostupný v Jupyteru.

Podrobnosti o připojení, SSH klíči a sparse-checkoutu jsou v lokálním
`AGENTS.md` v rodičovském adresáři projektu (z tohoto dokumentu
`../../AGENTS.md`). Tento soubor je mimo Git repozitář `JetBotGesta`, takže se
nepřenáší na GitHub ani na JetBota.
