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
| `scenes.py` | Gelände-Varianten (flat, rough, slope, stairs, ice) für dieselbe Figur |
| `train.py` | SAC- oder PPO-Training, Evaluation, Checkpoints und TensorBoard-Logs |
| `evaluate.py` | Policy testen, Video rendern und `rollout.npz` exportieren |
| `watch.py` | Live-Fenster: zeigt laufend den aktuellen Trainingsstand in Echtzeit |
| `live_view.py` | MuJoCo-Live-Fenster, von `train.py --live` und `watch.py` verwendet |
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
| `ice` | rutschiger Boden (Reibung 0.25 statt 0.9) |

Beobachtung und Aktionen sind in allen Szenen gleich. Die Höhe des Torsos wird
über dem Boden direkt darunter gemessen, nicht über z = 0. Darum lassen sich
Gewichte direkt übertragen. Üblicher Ablauf: auf flachem Boden lernen, dann in
der neuen Szene als **neuen Lauf** weitertrainieren (Feintuning):

```bash
python train.py --name sac_flat                                              # 1. Grundlage
python train.py --scene stairs --init-from runs/sac_flat --name sac_stairs   # 2. Feintuning
```

`--init-from` übernimmt die Gewichte (bei PPO auch die Normalisierung), beginnt
aber mit eigenem Ordner, Schrittzähler 0 und leerem Replay-Buffer. Der
ursprüngliche Lauf bleibt unverändert. Danach funktioniert `--resume` wie gewohnt.

Ein Modell ohne Feintuning in einer anderen Szene testen (Übertragbarkeit):

```bash
python evaluate.py runs/sac_flat --scene stairs --episodes 5
mjpython watch.py runs/sac_flat --scene slope
```

`watch.py` und `evaluate.py` verwenden ohne `--scene` die Szene des Trainingslaufs.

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

Der Reward ist derzeit:

`r = 2.0 * v_x + 2.0 * (nicht umgefallen) + 0.5 * aufrecht - 0.05 * Summe(a^2) - 0.2 * abs(v_y)`

Pro Schritt bringt Stehen etwa 2.5, Gehen mit 1 m/s etwa 4.5 und Rennen mit
3 m/s etwa 8.5. Laufen lohnt sich also deutlich mehr als Stehenbleiben.
Früher war der Bonus fürs Stehen mit 5 so hoch, dass Stehenbleiben fast so
attraktiv war wie Laufen. Der Bonus ist aber hoch genug, dass sich ein Sturz
nach vorne nicht lohnt, weil danach alle weiteren Boni wegfallen. Läufe mit
den alten Gewichten (vor dieser Änderung) haben andere Reward-Werte und sind
nur über Distanz und Geschwindigkeit vergleichbar.

Eine Episode endet, wenn der Torso unter 0,75 m über dem Boden fällt, oder spätestens nach
1.000 Schritten beziehungsweise 20 Sekunden. Zunächst ist zu erwarten, dass
der Roboter das Nicht-Umfallen lernt; stabiles Vorwärtsgehen braucht deutlich
länger. Hüpfen oder Schlurfen sind mögliche Folgen des aktuellen Reward-Shapings.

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
- [ ] Langes Training auf dem Mac
- [ ] Reward-Experimente und Vergleich der Lernkurven
- [ ] Feintuning auf anderen Szenen
- [ ] Video und Ergebnisse für die Präsentation
