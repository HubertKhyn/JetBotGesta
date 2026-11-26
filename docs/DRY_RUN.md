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
s rychlostí `1`, a `STOP` bez rychlosti. Levé a pravé zatáčení je obloukem
vpřed. Paket má nejvýše 512 bajtů; port 5005 je výchozí.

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
