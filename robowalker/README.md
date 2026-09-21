# RoboWalker

RoboWalker ist ein einfacher humanoider Roboter (ca. 1,58 m, 46 kg, 20 Motoren),
der mit Reinforcement Learning das Gehen lernen soll.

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
| `train.py` | SAC- oder PPO-Training, Evaluation, Checkpoints und TensorBoard-Logs |
| `evaluate.py` | Policy testen, Video rendern und `rollout.npz` exportieren |
| `plot_training.py` | Lernkurven aus den Monitor-CSV-Dateien zeichnen |
| `build_humanoid_blender.py` | Humanoid aus `humanoid.xml` in Blender aufbauen |
| `play_in_blender.py` | Exportierte Bewegung als Blender-Animation abspielen |
| `robowalker.blend` | vorbereitete Blender-Szene |
| `backup_vor_fhnw/` | ältere Sicherung des Blender-Build-Skripts |
| `runs/` | lokale Trainingsausgaben; wird nicht versioniert |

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

Ein Training kann fortgesetzt werden:

```bash
python train.py --resume runs/sac_v1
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
- bei PPO zusätzlich `vecnormalize.pkl`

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

# 2) Fortschritt live ansehen (zweites Terminal)
tensorboard --logdir runs          # -> http://localhost:6006, v.a. walk/distance_x

# 3) Auswerten + Video + Export für Blender
python evaluate.py runs/sac_v1 --episodes 5 --video runs/sac_v1/walk.mp4
python plot_training.py runs/sac_v1

# 4) In Blender: robowalker.blend öffnen -> Scripting -> play_in_blender.py -> Run Script -> Leertaste
```
Für den Bericht lohnt sich der Vergleich mehrerer Checkpoints
(`python evaluate.py runs/sac_v1 --checkpoint 400000`) und einer Zufalls-Policy (`--random`).

## Modell und Reward

Die Aktion besteht aus 20 Motorwerten im Bereich `[-1, 1]`. In dieser Reihenfolge
werden Abdomen, Hüfte, Knie, Knöchel, Schultern und Ellbogen angesteuert.
Die Motorwerte werden über `gear` in Drehmomente umgerechnet.

Der Reward ist derzeit:

`r = 1.25 * v_x + 5 * (nicht umgefallen) + 1.0 * aufrecht - 0.1 * Summe(a^2) - 0.2 * abs(v_y)`

Eine Episode endet, wenn der Torso unter 0,75 m fällt, oder spätestens nach
1.000 Schritten beziehungsweise 20 Sekunden. Zunächst ist zu erwarten, dass
der Roboter das Nicht-Umfallen lernt; stabiles Vorwärtsgehen braucht deutlich
länger. Hüpfen oder Schlurfen sind mögliche Folgen des aktuellen Reward-Shapings.

## Aktoren (Reihenfolge der Aktion)
abdomen_y, abdomen_z, hip_l_x/z/y, knee_l, ankle_l_y/x, hip_r_x/z/y, knee_r, ankle_r_y/x,
shoulder_l_x/y, elbow_l, shoulder_r_x/y, elbow_r. Aktion ∈ [-1, 1]^20, Moment = ctrl · gear.

## Status
- [x] Modell in MuJoCo und Blender, Gelenke getestet
- [x] Gymnasium-Umgebung und Reward
- [x] SAC-/PPO-Training mit Checkpoints und TensorBoard
- [x] Auswertung, Videoausgabe und Blender-Rollout
- [ ] Langes Training auf dem Mac
- [ ] Reward-Experimente und Vergleich der Lernkurven
- [ ] Video und Ergebnisse für die Präsentation
