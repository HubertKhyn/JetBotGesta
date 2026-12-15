# Dry-run: odesílání a příjem povelů bez motorů

Tato verze obsahuje pouze síťový přenos a simulaci výstupů. **Neimportuje
`jetbot.Robot`, neotevírá kameru a nemůže roztočit motory.** Hodnoty motorů v
logu jsou budoucí výchozí hodnoty pro kalibraci, ne ověřené nastavení robota.

## Rozhraní

PC odesílá UDP pakety v ASCII JSON s poli:

```text
protocol, version, session, sequence, command, speed
```

Příkazy jsou `FORWARD` s rychlostí `1` nebo `2`, `BACKWARD`, `LEFT`, `RIGHT`
s rychlostí `1`, a `STOP` bez rychlosti. Levé a pravé zatáčení je pomalá plynulá
rotace na místě (`±0.10`, volitelně nastavitelné přes `--turn-speed`). Paket má nejvýše 512 bajtů; port 5005 je výchozí.

Aktuální povel se opakuje zhruba každých 100 ms. Při výpadku platných paketů
přijímač po 500 ms zastaví simulované motory. Relace a rostoucí sekvence
brání převzetí běžícího odesílatele a zpožděným pohybovým paketům. Prioritní
`STOP` přijme i jiná relace. Během aktivní relace jsou ostatní pohybové povely
odmítnuty. Příjemce musí běžet nepřetržitě, jinak kontrola timeoutu
nestačí.

> UDP protokol není autentizovaný ani šifrovaný. Používej jej pouze v důvěryhodné
> izolované Wi-Fi/LAN, ne na veřejné síti. Neznámý účastník s přístupem k síti
> může poslat `STOP`; síťový watchdog nenahrazuje fyzické nouzové zastavení.

## Závislosti a spuštění

Používá se standardní knihovna Pythonu. Syntaxe zůstává kompatibilní s Pythonem
3.6.9 na JetBotovi. Dry-run lze zcela otestovat na PC.

Příkazy spouštěj z kořene **celého repozitáře**:

```bash
cd /home/hubert/Documents/skola/archpc2semestralka/JetBotGesta
python3 jetbot/receiver.py --host 127.0.0.1
```

V druhém terminálu otestuj opakování rychlosti 2 s konečným automatickým
zastavením. `--count 10` znamená sedm pohybových paketů a tři `STOP`:

```bash
python3 pc/sender.py 127.0.0.1 --command FORWARD --speed 2 --count 10
```

Po jeho skončení zastav lokální přijímač klávesami `Ctrl+C`. Síťový protokol je
jednosměrný a potvrzení přijetí neposílá; o přijetí informuje log přijímače.

Pro skutečný přenos z PC na JetBota nech přijímač na JetBotovi naslouchat na
všech rozhraních (`--host 0.0.0.0`, tedy bez argumentu `--host 127.0.0.1`) a na
PC použij adresu JetBota `10.251.168.130`. Oba koncové systémy musí být ve
stejné důvěryhodné síti a případný firewall musí povolit UDP na portu 5005:

```bash
# JetBot, pouze simulace
cd /home/jetbot/JetBotGesta
python3 jetbot/receiver.py --watchdog 0.5

# PC, zatím bez kamery i detekce gest
python3 pc/sender.py 10.251.168.130 --command FORWARD --speed 2 --forever
```

Při `--forever` `Ctrl+C` ukončí cyklus a odešle tři pakety `STOP`. Pokud PC
spadne nebo zmizí síť, JetBot zastaví watchdogem za 500 ms.

## Ověřený přenos PC → JetBot

Dne 2026-11-26 proběhl skutečný síťový test z PC `10.251.168.158` na JetBota
`10.251.168.130` přes SSH spuštěný simulovaný přijímač na dočasném UDP portu
55005. Výchozí port 5005 nebyl během testu nijak měněn jako služba.

JetBotův Python 3.6.9 spustil `jetbot/receiver.py` bez hardwarového importu.
Log potvrdil hodnoty simulovaného výstupu:

```text
State LEFT speed=1 -> left=0.15 right=0.40 (received valid command)
Discarded invalid packet ...: Invalid speed for command FORWARD.
State STOP speed=None -> left=0.00 right=0.00 (watchdog timeout after 0.500 s)
State STOP speed=None -> left=0.00 right=0.00 (explicit STOP ...)
State RIGHT speed=1 -> left=0.40 right=0.15 (received valid command)
```

Kromě záměrně neplatného paketu typu `speed=999` a watchdogu byla vyzkoušena
i kombinace `LEFT`, explicitní `STOP` a následný `RIGHT`. Při kontrolovaném
`SIGINT` po dokončení testu vzniklo `Drive STOP requested directly`, proces
skončil a testovací port byl uvolněný.

> Při spouštění Pythonu jako shell background job je potřeba znát rozdíl od
> interaktivního `Ctrl+C`: shell může procesu nastavit ignorování `SIGINT`.
> Jednoduchý `python ... &` proto není spolehlivý test ukončení. Nezávislý
> timeout/watchdog zůstává nutný i bez tohoto omezení. Použitý testovací
> démon s `start-stop-daemon` měl správné zpracování `SIGINT`.

UDP nepřináší samo o sobě potvrzení doručení; o přijetí tady informuje pouze
lokální log přijímače. `CommandSender`
po korektním `SIGINT` pošle tři `STOP` i při kombinaci `--forever
--no-auto-stop`. Pro konečný test s `--no-auto-stop` příkaz záměrně aktuální
pohybový povel dále neopakuje; ukončení nechá na watchdogu (bez explicitního
`STOP`).

## Integrace rozpoznávání gest osoby B

Program na PC nesmí vytvářet novou relaci pro každý snímek. Vytvoří jeden
`CommandSender` po spuštění, během běhu volá `send(Command(...))` při každé
aktualizaci stavu přibližně každých 100 ms (i při nezměněném gestu) a při
ukončení pošle `STOP`:

```python
from common.protocol import Command, CommandName
from pc.sender import CommandSender

with CommandSender("10.251.168.130") as sender:
    # Aktualizovat v pravidelném cyklu, ne jen při změně rozpoznaného gestu.
    sender.send(Command(CommandName.FORWARD, 2))
    sender.send(Command(CommandName.STOP, None))
```

Logika MediaPipe, filtrace a mapování gest zatím není implementovaná a pro tento
dry-run není potřeba.

## Kontroly a známé hranice

Na PC z kořene repozitáře:

```bash
python3 -m unittest discover -v
uvx ruff check .
```

V `finally` se při normálním ukončení i `Ctrl+C` přijímače volá přímo
`drive.stop()` a zavře se socket. V případě nestandardního ukončení (například
`SIGKILL`, vypnutí napájení, zabití procesu) se `finally` nemusí
provést; fyzické zastavení proto nesmí záviset jen na tomto softwaru.

`stop()` záměrně požádá o zastavení i při již zastaveném stavu, aby při
ukončení nezáviselo na posledním síťovém povelu. Opakovaná volání jsou pro
simulaci bezpečná; chování budoucího hardwarového ovladače je nutné otestovat
zvlášť, teprve po výslovném souhlasu s aktivací motorů.

Přepnutí `STOP` není spolehlivě potvrzeno UDP. Tři opakování snižují pravděpodobnost
ztráty, negarantují doručení. Kdyby byl potřeba potvrzovaný přenos, musí se
protokol rozšířit, nikoli pouze zvýšit počet opakování.

Na JetBotovi nejsou v pracovním stromu `tests/` kvůli sparse-checkoutu. Pro
ověření Pythonu 3.6 se testy spouštějí z dočasného úplného Git archivu mimo
`~/JetBotGesta`, nikoli vytvářením druhého trvalého klonu. Do dočasného
adresáře tedy patří i případné zápisy Python cache; po kontrole jej odstraň. V samotném checkoutu lze moduly zkontrolovat takto:

```bash
cd /home/jetbot/JetBotGesta
PYTHONDONTWRITEBYTECODE=1 python3 jetbot/receiver.py --help
```

Tím se předejde zbytečnému zanechání `__pycache__` v čistém vzdáleném checkoutu.
