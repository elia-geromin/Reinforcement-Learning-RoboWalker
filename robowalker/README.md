# RoboWalker

RoboWalker ist ein einfacher humanoider Roboter (ca. 1,58 m, 46 kg, 20 Motoren),
der mit Reinforcement Learning das Gehen lernt. Ergebnisse auf einen Blick:
[README im Hauptordner](../README.md).

MuJoCo übernimmt die Physik und das Training. Blender wird für den Aufbau,
das Rendering und die Wiedergabe gelernter Bewegungen verwendet. Die Geometrie
kommt aus `humanoid.xml`, damit MuJoCo und Blender dasselbe Modell verwenden.

## Voraussetzungen

- macOS, Linux oder Windows
- Python 3.10 bis 3.12
- Blender 4.x oder neuer für Aufbau und Wiedergabe

Das Training benötigt keine Blender-Installation. Für die Videoausgabe wird
`imageio[ffmpeg]` verwendet; die Abhängigkeit ist bereits in
`requirements.txt` enthalten.

## Projektstruktur
| Datei | Zweck |
|---|---|
| `humanoid.xml` | MuJoCo-Modell und einzige Quelle der Geometrie |
| `robowalker_env.py` | Gymnasium-Umgebung mit Beobachtung, Aktion, Reward und Abbruchbedingung |
| `scenes.py` | Gelände-Varianten (flat, rough, slope, stairs, ice, parcours, terrain) für dieselbe Figur |
| `terrain.py` | Zufallsgelände-Generator für die Szene `terrain` (bei jeder Episode neu, Schwierigkeit 0..1) |
| `train.py` | SAC- oder PPO-Training, Evaluation, Checkpoints und TensorBoard-Logs |
| `evaluate.py` | Policy testen, Video rendern und `rollout.npz` exportieren |
| `watch.py` | Live-Fenster: zeigt laufend den aktuellen Trainingsstand in Echtzeit |
| `bench.py` | Leistungstest: Trainingstempo dieses Rechners (CPU, parallel, GPU, MJX), Ergebnisse nach `bench_results/` und Vergleich mit `--compare` |
| `ANLEITUNG_PC.md` | zweiten Rechner (Windows-PC, WSL2 mit NVIDIA) einrichten und mit dem Mac vergleichen |
| `race.py` | Rennen: alle laufenden Bots gleichzeitig in einem Live-Fenster, je eigene Bahn und Farbe (trainiert nichts) |
| `test_bots.py` | alle laufenden Bots in allen Szenen testen (trainiert nichts), Tabelle und Videos nach `tests/` |
| `allround.py` | Allrounder-Test: 10 Prüfungen (Szenen, Gelände, Eis, Stösse), Gesamtnote 0–100 pro Bot |
| `gangreferenz.py` | Referenzbewegung des menschlichen Gangs (gerundete Richtwerte), die `ppo_mensch_*` nachahmt |
| `gangbild.py` | Gang messen (Tempo, Schritte, Knie, Symmetrie) und mit Richtwerten für Menschen vergleichen |
| `gelaendetest.py` | Gelände-Test: Wie oft erreicht ein Bot das Ziel ohne Sturz? |
| `start_mensch.sh`, `start_mensch_gelaende.sh` | Trainings `ppo_mensch_a` bis `d` bzw. `e` bis `r` starten (nochmals = fortsetzen) |
| `start_runde*`, `start_sac_*`, `start_resume.ps1` | Startskripte der früheren SAC-Runden (macOS `.sh`, Windows `.ps1`) |
| `live_view.py` | MuJoCo-Live-Fenster, von `train.py --live` und `watch.py` verwendet |
| `plot_training.py` | Lernkurven aus den Monitor-CSV-Dateien zeichnen |
| `build_humanoid_blender.py` | Humanoid aus `humanoid.xml` in Blender aufbauen |
| `play_in_blender.py` | Exportierte Bewegung als Blender-Animation abspielen |
| `robowalker.blend` | vorbereitete Blender-Szene |
| `backup_vor_fhnw/` | ältere Sicherung des Blender-Build-Skripts |
| `runs/` | Trainingsläufe. Versioniert sind Modelle, Einstellungen und Messdaten; dazu pro Lauf einige frühe und späte Videos (siehe „Trainingsvideos“). Checkpoints, Replay-Buffer und die übrigen Videos bleiben lokal |
| `tests/` | Ergebnisse von `test_bots.py` (Tabelle `ergebnis.md` und Videos); wird nicht versioniert |
| `runs_archiv/` | Trainingsordner gestoppter Läufe (Checkpoints, Replay-Buffer, TensorBoard-Logs), damit `runs/` und TensorBoard nur die aktuellen zeigen; wird nicht versioniert. Weiter auswerten z. B. mit `python evaluate.py runs_archiv/sac_v3d` oder `tensorboard --logdir runs_archiv` |
| `EXPERIMENTE.md` | **Übersicht aller Trainingsläufe**: Gewichte, Status, Ergebnis, Ablage (Startprotokoll wird von `train.py` nachgeführt) |
| `praesentation/` | Präsentation (`RoboWalker_RL_v2.pptx`), PDF-Fassung (`qa.pdf`) und Videos |
| `archiv/` | archivierte Videos und Modelle abgeschlossener Läufe (`sac_v1`, `sac_v2`, `sac_v3`, `sac_v3a`, `sac_v3b`, `sac_v3c`, `sac_v3d`, `sac_v3g`), jeweils mit `GEWICHTE.md`; Übersicht in `EXPERIMENTE.md` |

## Installation

Alle Befehle werden im Repository-Root ausgeführt:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r robowalker/requirements.txt
cd robowalker
```

Falls `python3.12` nicht verfügbar ist, kann bei einer kompatiblen Python-Version
auch `python3` verwendet werden. Die Installation lässt sich prüfen:

```bash
python -m pip check
```

## Training

Kurzer Funktionstest:

```bash
python train.py --steps 20000 --name test
```

Empfohlenes SAC-Training (Standard: 2 Millionen Schritte):

```bash
python train.py --name sac_v1
```

Alternativ PPO mit standardmässig acht parallelen Umgebungen:

```bash
python train.py --algo ppo --steps 20000000 --name ppo_v1
```

### Reward-Varianten parallel testen

Einzelne Gewichte lassen sich pro Lauf ändern, ohne den Code anzufassen. Nicht genannte
Gewichte behalten den Standardwert (Reward v2.1):

```bash
python train.py --name sac_v3b --reward w_upright=2 --note "Aufrecht-Belohnung verdoppelt"
```

Alle Gewichte werden in `runs/<name>/config.json` (`reward_weights`) gespeichert. `--resume`,
`watch.py` und `evaluate.py` übernehmen sie automatisch. Beim Fortsetzen ist `--reward`
nicht erlaubt, ein Lauf behält immer seine Gewichte. Zusätzlich entsteht
`runs/<name>/GEWICHTE.md`, und der Lauf wird in **`EXPERIMENTE.md`** eingetragen. Dort steht
die Übersicht aller Läufe mit Ergebnis und Ablageort.

Mehrere Läufe gleichzeitig: jeder mit eigenem `--name` (nie zwei Prozesse im selben Ordner)
und je einem eigenen Terminal. Auf einem Mac mit 4 Leistungskernen sind 3–4 parallele
SAC-Läufe sinnvoll. Jeder Lauf nutzt standardmässig nur einen PyTorch-Thread (`--threads 1`),
damit sie sich nicht gegenseitig ausbremsen.

Ein Training kann fortgesetzt werden:

```bash
python train.py --resume runs/sac_v1
```

Beim Fortsetzen wird automatisch der **neueste** gespeicherte Stand geladen
(`final_model`, `latest_model` oder letzter Checkpoint, nach Änderungsdatum).
Auch nach einem harten Abbruch (Terminal geschlossen, Absturz) gehen so höchstens
20'000 Schritte verloren. Bei SAC wird zusätzlich der Replay-Buffer
(`replay_buffer.npz`, bis ca. 900 MB) alle 100'000 Schritte und beim Beenden
gesichert und wieder geladen. `--steps` gibt beim Fortsetzen die Anzahl
*zusätzlicher* Schritte an. Sauber beenden: **Ctrl+C** und auf „Fertig nach …“ warten.

Fortschritts-Videos: Bei Schritt 0 und danach alle 200'000 Schritte entsteht
`runs/<name>/videos/step_XXXXXXXX.mp4` (max. 10 s, immer gleicher Start). So lässt
sich nachverfolgen, wie der Roboter vom Umfallen zum Laufen kommt. Anpassen mit
`--video-every 100000`, abschalten mit `--no-video`.

**Dauer und Ressourcen:** SAC schafft auf einem Apple M5 rund 400 Schritte pro
Sekunde. 2 Millionen Schritte dauern damit grob 1,5–2 Stunden. Ein Lauf belegt
bis etwa 1 GB Speicher (vor allem `replay_buffer.npz`). Damit der Mac nicht
einschläft und das Training stoppt, mit `caffeinate` starten:

```bash
caffeinate -i python train.py --name sac_v1
```

Während des Trainings TensorBoard in einem zweiten Terminal starten:

```bash
cd robowalker
source ../.venv/bin/activate
tensorboard --logdir runs
```

TensorBoard ist danach unter `http://localhost:6006` erreichbar. Besonders
relevant sind `walk/distance_x`, `walk/x_velocity` und `walk/episode_seconds`.

Ein Lauf erzeugt unter `runs/<name>/` unter anderem:

- `best_model.zip` und `final_model.zip`
- `checkpoints/` mit Zwischenständen
- `monitor/` mit Episodenstatistiken
- `eval/` und `tb/` mit Evaluation und TensorBoard-Daten
- `latest_model.zip` mit dem aktuellen Stand für `watch.py`
- `videos/` mit Fortschritts-Videos alle 200'000 Schritte
- bei SAC `replay_buffer.npz` zum Fortsetzen
- bei PPO zusätzlich `vecnormalize.pkl`

### Menschlicher Gang (seit 15.12.2026)

`ppo_mensch_c` geht wie ein Mensch (flacher Boden). Er ahmt eine Referenzbewegung nach (`gangreferenz.py`),
trainiert mit PPO in ca. 50 Minuten. Aufbau, Messwerte und Grenzen: `EXPERIMENTE.md`, „Menschlicher Gang“.

```bash
mjpython watch.py runs/ppo_mensch_c --model best      # live ansehen
python gangbild.py runs/ppo_mensch_c                  # Gang messen und mit Richtwerten für Menschen vergleichen
./start_mensch.sh ppo_mensch_c                        # trainieren (nochmals = fortsetzen)
mjpython watch.py runs/ppo_mensch_q --model best --scene stairs   # Gelände-Bot auf der Treppe
python gelaendetest.py runs/ppo_mensch_q              # Steine, Rampe, Treppe, Eis, Parcours
```

### Trainingsvideos

Von jedem Lauf liegen frühe und späte Videos im Repo, der Dateiname nennt die Trainingsschritte (`step_00200000.mp4` = 200'000):

- `archiv/*/`: `sac_v1` bis `sac_v3d` und `sac_v3g`, alle Videos
- `runs/<name>/videos/`: alle übrigen Läufe, jeweils die ersten und letzten Stände
- `*_treppe.mp4` (`ppo_mensch_e` bis `r`) und alle Videos von `sac_v5*`: am 16.12.2026 aus gespeicherten Ständen nachträglich
  aufgenommen, weil diese Läufe keine Videos hatten. `*_flach.mp4` zeigt flachen Boden.

Jedes Video ist **ein** Versuch mit festem Startzustand, nicht der beste. Auch ein guter Bot kann darin stürzen; wie
zuverlässig er ist, zeigen die Tests in `EXPERIMENTE.md`. `sac_v8a` brach früh ab und hat darum nur zwei Videos.

## Live zusehen

Auf macOS braucht das Live-Fenster `mjpython` statt `python` (wird mit `mujoco`
installiert). Maus ziehen dreht die Kamera, Scrollen zoomt. Das Fenster zu
schliessen beendet nur die Anzeige, nicht das Training.

**Variante A – das Training selbst ansehen.** Jeder Trainingsversuch wird
angezeigt, inklusive Ausprobieren; jedes Umfallen startet einen neuen Versuch:

```bash
mjpython train.py --name sac_v1 --live
mjpython train.py --name sac_v1 --live --live-speed 1   # Echtzeit, bremst das Training stark
```

**Variante B – Training in voller Geschwindigkeit, zweites Fenster zeigt den
aktuellen Stand in Echtzeit.** `watch.py` lädt automatisch jeden neuen Stand,
den `train.py` alle 20'000 Schritte als `latest_model.zip` speichert:

```bash
python train.py --name sac_v1          # Terminal 1
mjpython watch.py runs/sac_v1          # Terminal 2
```

## Auswertung und Lernkurven

Das beste Modell über fünf Episoden auswerten:

```bash
python evaluate.py runs/sac_v1 --episodes 5
```

Video rendern und die längste Episode als Blender-Rollout exportieren:

```bash
python evaluate.py runs/sac_v1 --episodes 5 --video runs/sac_v1/walk.mp4
```

Statt des besten Modells kann das finale Modell oder ein Checkpoint verwendet werden:

```bash
python evaluate.py runs/sac_v1 --model final
python evaluate.py runs/sac_v1 --checkpoint 400000
```

Eine Zufalls-Policy dient als Vergleich:

```bash
python evaluate.py --random --episodes 5 --out runs/random_rollout.npz
```

Lernkurven eines oder mehrerer Läufe zeichnen:

```bash
python plot_training.py runs/sac_v1
python plot_training.py runs/sac_v1 runs/ppo_v1 --out runs/comparison.png
```

Die Grafik enthält Episoden-Reward, Standdauer und gelaufene Distanz.

## Blender

1. `robowalker.blend` in Blender öffnen.
2. Falls keine Szene vorhanden ist: Im Scripting-Workspace
	`build_humanoid_blender.py` öffnen und ausführen. Das Skript lädt das
	benachbarte `humanoid.xml` und erstellt die Collection `RoboWalker`.
3. Zuerst mit `evaluate.py` eine `rollout.npz` erzeugen.
4. `play_in_blender.py` im Scripting-Workspace öffnen und ausführen.
5. Mit der Leertaste die Animation abspielen.

Ohne weitere Einstellung verwendet `play_in_blender.py` die zuletzt geänderte
Datei unter `runs/*/rollout.npz`. Für eine bestimmte Datei kann oben im Skript
`ROLLOUT_PATH` gesetzt werden.

## Szenen und Übertragen auf neues Gelände

Derselbe Roboter kann in verschiedenen Szenen laufen (`scenes.py`). Das Gelände
wird beim Laden ergänzt, `humanoid.xml` bleibt unverändert.

| Szene | Gelände |
|---|---|
| `flat` | ebener Boden (Standard) |
| `rough` | verstreute kleine Platten, 1–5 cm hoch |
| `slope` | ab 2 m eine Rampe mit 8° Steigung, danach Plateau |
| `stairs` | ab 2 m 12 Stufen à 8 cm, danach Plateau |
| `ice` | rutschiger Boden (Reibung 0.25 statt 0.9; seit 18.11.2026 wirksam, vorher galt die Fuss-Reibung) |
| `terrain` | **Zufallsgelände, bei jeder Episode neu** (Steine, Rampen, Treppen hoch/runter, Balken), Schwierigkeit 0..1 mit Lehrplan; zum Trainieren auf Gelände ohne Auswendiglernen |
| `parcours` | Test-Parcours, ca. 45 m: Steine (2–6 m), drei Querbalken 4/7/10 cm (7–10 m), 8 Stufen à 6 cm hoch, Plateau, 8 Stufen runter (12–20,4 m), Rampe 8° (22–27 m), Ziel-Plateau |

Beobachtung und Aktionen sind in allen Szenen gleich. Die Höhe des Torsos wird
über dem Boden direkt darunter gemessen, nicht über z = 0. Darum lassen sich
Gewichte direkt übertragen. Üblicher Ablauf: auf flachem Boden lernen, dann in
der neuen Szene als **neuen Lauf** weitertrainieren (Feintuning):

```bash
python train.py --name sac_flat                                              # 1. Grundlage
python train.py --scene stairs --init-from runs/sac_flat --name sac_stairs   # 2. Feintuning
```

`--init-from` nimmt einen Lauf-Ordner (neuester Stand) oder eine bestimmte Datei, z. B.
`runs/sac_v3e/checkpoints/model_37200000_steps.zip` oder `runs/sac_v3f/best_model.zip`.

**Höhenkarte:** Mit `--reward height_scan=1` sieht der Bot das Gelände vor sich (24 Höhenwerte
bis 1,2 m voraus). Startet man so mit `--init-from` von einem Bot ohne Höhenkarte, wird dessen
Netz automatisch um die neuen Eingänge erweitert (Gewichte 0, Verhalten anfangs identisch).
Beispiel Gelände-Training: Abschnitt „Runde 4“ in `EXPERIMENTE.md`.

**Feintuning ist geschützt** (Standard bei `--init-from`, SAC): Die ersten 100'000 Schritte sammelt
der übernommene Bot selbst Erfahrung (statt Zufallsaktionen), die ersten 300'000 Schritte lernt nur
der Critic, die Lernrate ist 1e-4 und die Erkundungsstärke bleibt fest. Ohne das verlernte der Bot
das Gehen innert weniger tausend Schritte (siehe `EXPERIMENTE.md`, Runde 4, Fehlstart, und Learning 9).
Dasselbe gilt für `--resume`, wenn der Replay-Buffer fehlt (z. B. Lauf aus Git auf einem anderen Rechner).
Mit `--init-buffer` kommt der Replay-Buffer des Ausgangslaufs mit (`replay_buffer.npz`, nicht in Git);
dann genügen 5'000 Schritte Aufwärmen und 50'000 Schritte eingefrorener Actor (Runde 6, Learning 10).

**Schutz gegen Q-Divergenz** (SAC, Standard bei neuen Läufen, Learning 11): Der Critic lernt mit halber
Lernrate (`--critic-lr-factor 0.5`), Gradienten von Actor und Critic werden auf Norm 100 begrenzt
(`--max-grad-norm 100`), und ein Wächter (`--guard 4`) springt auf den letzten guten Stand zurück, wenn der
geglättete Critic-Fehler über das 4-Fache seines Normalwerts steigt: Actor 20'000 Schritte eingefroren,
Lernrate x 0,7 (erholt sich danach langsam). Gesichert werden nur ruhige Stände. Vor der Freigabe eines
eingefrorenen Actors prüft er, ob der Critic schon zur Policy passt (`actor_loss` stabil), und verlängert sonst
das Einfrieren. Springt er 5-mal in Folge auf denselben Stand zurück, ohne dass ein neuer ruhiger Stand
dazukommt, zieht er die Notbremse und beendet das Training sauber (Learning 13). Achtung bei `--init-buffer`: Der Buffer muss zum Startstand passen (Learning 12). Rücksprünge stehen in `runs/<name>/guard.log` und in
TensorBoard unter `guard/`. Je mit `0` bzw. `1` abschaltbar. Ältere Läufe setzen beim `--resume` ohne diese
Schutzwerte fort, ausser sie werden beim Aufruf angegeben.

**Allrounder-Optionen** (Runde 5, alle über `--reward`, standardmässig aus): `friction_min=0.25`
(zufällige Reibung bis `friction_max`), `push_force=80` (Stösse in N), `level_mix=0.3` (gemischte
Gelände-Schwierigkeit), `curr_safe=1` (Lehrplan zählt sicheres Ankommen), `w_clearance=1.5`
(Fussfreiheit im Schwung). `--eval-mix` wählt `best_model` über einen Mix aus Schwierigkeit und Reibung.
Seit Runde 8: `drill_mix=0.3` (Anteil Hindernis-Übungen: mehr Treppen und Balken, Höhe zufällig 0,35–0,9
statt Lehrplan-Stufe, also Stufen bis ca. 13 cm; zählen nicht für den Lehrplan, in Eval und Tests aus).
TensorBoard: `terrain/drill_distance_x` und `terrain/normal_distance_x`.

`--init-from` übernimmt die Gewichte (bei PPO auch die Normalisierung), beginnt
aber mit eigenem Ordner, Schrittzähler 0 und leerem Replay-Buffer (ausser mit `--init-buffer`). Der
ursprüngliche Lauf bleibt unverändert. Danach funktioniert `--resume` wie gewohnt.

Ein Modell ohne Feintuning in einer anderen Szene testen (Übertragbarkeit):

```bash
python evaluate.py runs/sac_flat --scene stairs --episodes 5
mjpython watch.py runs/sac_flat --scene slope
```

`watch.py` und `evaluate.py` verwenden ohne `--scene` die Szene des Trainingslaufs.

### Alle Bots testen (zweite Session, trainiert nichts)

`test_bots.py` nimmt den aktuellen Stand (`latest_model.zip`) aller Bots in `runs/` und
lässt jeden in jeder Szene 5-mal laufen (max. 30 s, deterministisch). Das Training läuft
dabei ungestört weiter, es werden nur Modelle gelesen. Dauer ca. 3 min für 3 Bots.

```bash
cd ~/Github/Reinforcement-Learning-RoboWalker/robowalker && source ../.venv/bin/activate
python test_bots.py --video                       # alle Bots, alle Szenen, mit Videos
python test_bots.py --scenes parcours --video     # nur der Parcours
python test_bots.py --every 60                    # stündlich wiederholen
mjpython watch.py runs/sac_v3e --scene parcours --seconds 45   # einem Bot live zuschauen
mjpython race.py                                  # alle Bots gleichzeitig im Parcours (Rennen)
```

Ergebnis: Tabelle (ohne Sturz, Ø Distanz, Tempo, im Parcours der erreichte Abschnitt)
im Terminal und in `tests/<datum_zeit>/ergebnis.md`, Videos daneben.

Die Bots sind **blind**: Sie spüren nur ihren Körper, sehen das Gelände aber nicht.
Ohne Feintuning in der jeweiligen Szene (`--init-from`) scheitern sie deshalb meist am
ersten Hindernis.

## Agent und Umgebung

Das Projekt folgt dem üblichen RL-Kreislauf: Der Agent wählt eine Aktion a_t,
die Umgebung simuliert 20 ms und gibt die nächste Beobachtung O_t+1 und den
Reward r_t+1 zurück. Dann folgt der nächste Schritt.

| Begriff | Im Projekt |
|---|---|
| Agent | SAC- oder PPO-Policy (MLP 256×256) aus Stable-Baselines3, `train.py` |
| Umgebung | `RoboWalkerEnv` in `robowalker_env.py`, Physik mit MuJoCo |
| Aktion a_t | 20 Motorwerte in `[-1, 1]` |
| Beobachtung O_t | 51 Werte: Torso-Höhe über Boden, Orientierung, 20 Gelenkwinkel, alle Geschwindigkeiten |
| Zustand s_t | Die Beobachtung enthält den vollständigen physikalischen Zustand ausser der x/y-Position, die für die Entscheidung keine Rolle spielt. O_t ≈ s_t, das Problem ist Markov und braucht kein Gedächtnis. |
| Reward r_t+1 | siehe unten, berechnet aus der Bewegung während des Schritts |
| Episodenende | `terminated` = umgefallen, `truncated` = Zeitlimit (wird beim Lernen unterschiedlich behandelt) |

## Modell und Reward

Die Aktion besteht aus 20 Motorwerten im Bereich `[-1, 1]`. In dieser Reihenfolge
werden Abdomen, Hüfte, Knie, Knöchel, Schultern und Ellbogen angesteuert.
Die Motorwerte werden über `gear` in Drehmomente umgerechnet.

### Reward v2.1 (seit 14.11.2026)

Ziel ist ruhiges, **menschenähnliches Gehen** mit etwa 1,3 m/s, nicht möglichst schnelles Rennen.

| Term | Gewicht | Wirkung |
|---|---|---|
| `+ w_forward * min(v_x, 1.3)` | 3.0 | Vorwärts lohnt sich nur bis zum Zieltempo 1,3 m/s |
| `- w_overspeed * max(0, v_x - 1.3)` | 1.0 | Schneller als 1,3 m/s kostet wieder |
| `+ w_healthy` | 2.5 | Bonus pro Schritt fürs Nicht-Umfallen |
| `+ w_upright * exp(-(Neigung / 0.3 rad)^2)` | 1.0 | Torso aufrecht; 5° Neigung ≈ 0,97, 15° ≈ 0,47 |
| `- w_heading * \|Gier-Winkel Torso\|` | 0.5 | Oberkörper schaut nach vorne, ist nicht verdreht |
| `- w_angvel * \|ω_Torso\|²` | 0.005 | Oberkörper wackelt und schaukelt nicht |
| `- w_ctrl * Σ a²` | 0.05 | Energieaufwand |
| `- w_smooth * Σ (a - a_vorher)²` | 0.02 | keine ruckartigen Motorwechsel |
| `- w_arm * Σ Gewicht · (q_Arm - q_Ruhe)²` | 0.3 | Arme locker hängend, leicht gebeugt; Vor-/Rückschwung wird nur halb so stark bestraft wie seitliches Abspreizen |
| `+ w_air * clip(Luftzeit - 0.3 s, -0.1, 0.3)` | 10 | pro Fussaufsetzen: richtige Schritte (Fuss ≥ 0,3 s in der Luft) statt Schlurfen |
| `- w_flight * (beide Füsse in der Luft)` | 0.5 | Gehen statt Hüpfen oder Rennen |
| `- w_slip * Σ v_Fuss² bei Bodenkontakt` | 0.2 | Füsse rutschen nicht über den Boden |
| `- w_lateral * \|v_y\|` | 0.2 | kein seitliches Abdriften |
| `+ w_knee * min(v_x/1.3, 1) * Σ_Schwungbein min(Knie / 57°, 1)` | 0 (optional, seit 17.11.) | Knie im Schwungbein beugen statt Stelzengang. Zählt nur bei Vorwärtstempo, damit Stehen mit angezogenem Bein nichts bringt. Standard 0, damit alte Läufe unverändert bleiben; einschalten mit `--reward w_knee=1` |

Der Reward ist die einfache Summe aller Terme. Gemessen pro Schritt: zufälliges Zappeln
etwa 1,0, Stehenbleiben etwa 1,0, das schnelle Rennen aus v1 nur etwa 1,2 (Tempo- und
Rutschstrafe), sauberes Gehen mit 1,3 m/s grob 6. Auch Zappeln bringt noch mehr als 0,
also lohnt sich Umfallen nie.

#### Korrektur v2.0 → v2.1: Warum er mit v2.0 nur herumstand

Die erste Version von v2 (Lauf `sac_v2`, ca. 2 Mio. Schritte; Videos, Modelle und
Beschreibung in `archiv/2026-11-14_reward_v2.0_sac_v2/GEWICHTE.md`) rechnete
`r = w_healthy + max(0, Summe aller anderen Terme)`. Damit sollte Umfallen am Anfang nie
attraktiv sein. In der Praxis war die Summe der übrigen Terme aber bei **91 %** aller
Schritte negativ. Sie wurde auf 0 gekappt, und der Reward war fast immer genau **2,00**,
egal ob er stand, zappelte oder vorwärts ging. Ohne Unterschied im Reward gibt es nichts
zu lernen ausser „nicht umfallen“. Er stand also nur herum, mit beiden Armen seitlich
ausgestreckt (T-Pose), und kam pro Episode im Median 0,01 m weit. Hauptgrund war die Energie-Strafe `w_ctrl = 0.1`, die schon
beim reinen Stehen etwa 0,9 pro Schritt kostete.

Änderungen in v2.1: keine Kappung mehr; `w_ctrl` 0,1 → 0,05, `w_smooth` 0,05 → 0,02,
`w_angvel` 0,01 → 0,005 (die Strafen dürfen das Lernsignal nicht überdecken);
`w_forward` 2,0 → 3,0 und `w_healthy` 2,0 → 2,5, damit Vorwärtsgehen klar mehr bringt
als Stehen und Leben trotzdem immer positiv bleibt.

Eine Episode endet, wenn der Torso unter 0,75 m über den Boden fällt, **mehr als 60°
geneigt ist** (neu in v2) oder spätestens nach 1.000 Schritten bzw. 20 Sekunden.

Beobachtung (51 Werte) und Aktionen (20 Werte) sind gegenüber v1 **unverändert**. Alte
Modelle lassen sich darum weiter laden, mit `evaluate.py` abspielen oder per
`--init-from` als Startpunkt verwenden. Ihre Reward-Werte sind aber nicht mit v2
vergleichbar, nur Distanz und Geschwindigkeit.

### Warum die Gewichte angepasst wurden

Mit Reward v1 lief der Lauf `sac_v1` rund 9,3 Mio. Schritte. Videos, Modelle und eine
genaue Beschreibung liegen in `archiv/2026-11-14_reward_v1_sac_v1/` (`GEWICHTE.md`).
Der Roboter kam zwar vorwärts, aber überhaupt nicht menschenähnlich:

| Beobachtung mit v1 | Ursache in v1 | Änderung in v2 |
|---|---|---|
| rennt rund 3 m/s, instabil (nur ca. 40 % der Episoden ohne Sturz) | `2.0 * v_x` ohne Obergrenze: je schneller, desto besser | Zieltempo 1,3 m/s, darüber Abzug |
| lehnt sich stark nach hinten | `0.5 * up_z` ist bei 15° Neigung noch 0,48, also fast keine Strafe | Glockenkurve über den Neigungswinkel, Gewicht 1,0; Abbruch ab 60° |
| Oberkörper zur Seite gedreht | keine Strafe | `w_heading`, `w_angvel` |
| rechter Arm steif nach vorne, linker am Körper | Arme waren dem Reward egal | `w_arm` zieht zur Ruhehaltung |
| kurze, schnelle Trippel- und Rutschschritte mit gestreckten Knien | nichts belohnt richtige Schritte | Luftzeit-Bonus, Rutsch- und Flugphasen-Strafe |
| hektische Bewegungen | kleine Energie-Strafe (0,05), keine Glättung | `w_ctrl` 0,1, neu `w_smooth` |

Weil sich der Reward grundlegend ändert, startet das Training **von vorne** (`runs/sac_v3` mit v2.1;
`runs/sac_v2` war der missglückte Versuch mit v2.0, siehe oben).
Der alte Replay-Buffer und der Critic schätzen die Belohnung noch nach v1 und würden
das Lernen in die falsche Richtung ziehen.

Zusätzlich wurde der sichtbare Boden in `humanoid.xml` von 20 × 20 m auf 200 × 200 m
vergrössert. In den alten Videos lief der Roboter nach 20 m „ins Schwarze“.

### Reward v1 (bis 13.11.2026)

`r = 2.0 * v_x + 2.0 * (nicht umgefallen) + 0.5 * up_z - 0.05 * Σ a² - 0.2 * |v_y|`

Noch früher galt `w_forward=1.25`, `w_healthy=5.0`, `w_upright=1.0`, `w_ctrl=0.1`.
Damit war Stehenbleiben fast so attraktiv wie Laufen.

### Aktoren (Reihenfolge der Aktion)

`abdomen_y`, `abdomen_z`, `hip_l_x/z/y`, `knee_l`, `ankle_l_y/x`,
`hip_r_x/z/y`, `knee_r`, `ankle_r_y/x`, `shoulder_l_x/y`, `elbow_l`,
`shoulder_r_x/y`, `elbow_r`. Aktion: `[-1, 1]^20`, Moment: `ctrl * gear`.

## Status
- [x] Modell in MuJoCo und Blender, Gelenke getestet
- [x] Gymnasium-Umgebung und Reward
- [x] SAC-/PPO-Training mit Checkpoints und TensorBoard
- [x] Auswertung, Videoausgabe und Blender-Rollout
- [x] Live-Ansicht während des Trainings (`--live`, `watch.py`)
- [x] Robustes Fortsetzen nach Abbruch, inkl. SAC-Replay-Buffer
- [x] Fortschritts-Videos alle 200'000 Schritte
- [x] Szenen (rough, slope, stairs, ice) und Feintuning mit `--init-from`
- [x] Test-Parcours und `test_bots.py` (alle Bots in allen Szenen testen)
- [x] Zufallsgelände mit Lehrplan (`--scene terrain`) und Höhenkarte (`height_scan=1`), Netz-Erweiterung bei `--init-from`
- [x] Reward v2 und v2.1: menschenähnliches Gehen statt Rennen (v1-Lauf archiviert)
- [x] SAC-Runden 1 bis 8 ausgewertet und abgeschlossen, inkl. Gelände-Training (siehe `EXPERIMENTE.md`)
- [x] Menschlicher Gang auf flachem Boden durch Nachahmen (`ppo_mensch_c`)
- [x] Menschlicher Gang auf Steinen, Rampe, Treppe, Eis und Parcours (`ppo_mensch_q`)
- [x] Videos und Ergebnisse für die Präsentation

Noch offen:

- [ ] Normale Treppen mit ca. 17 cm hohen Stufen (getestet sind 8 cm)
- [ ] Gelände-Bot so natürlich gehen lassen wie `ppo_mensch_c` (seine Schritte links und rechts sind ungleicher)
