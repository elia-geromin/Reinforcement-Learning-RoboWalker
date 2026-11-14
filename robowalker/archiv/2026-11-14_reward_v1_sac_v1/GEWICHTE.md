# Archiv: Lauf `sac_v1` mit Reward v1 (13.–14.11.2026)

Diese Videos zeigen, wie der RoboWalker mit dem **alten Reward (v1)** trainiert wurde.
Am 14.11.2026 wurde der Reward auf v2 umgestellt (siehe `README.md`, Abschnitt
„Modell und Reward“), und das Training begann von vorne. Damit die alten Ergebnisse
nicht verloren gehen, liegen sie hier.

## Inhalt dieses Ordners

| Datei | Inhalt |
|---|---|
| `videos/step_XXXXXXXX.mp4` | 47 Fortschritts-Videos, Schritt 0 bis 9,2 Mio., alle 200'000 Schritte (max. 10 s, 50 fps, immer gleicher Start, deterministische Policy) |
| `best_model.zip` | bestes Modell laut Evaluation (9'290'000 Schritte) |
| `final_model.zip` | Stand beim Abbruch (9'305'465 Schritte) |
| `config.json` | Trainings-Parameter des Laufs |
| `evaluations.npz` | Evaluationsdaten (nur ab dem letzten Fortsetzen, ca. 9,0–9,3 Mio.) |

Checkpoints, TensorBoard-Logs und Replay-Buffer liegen weiterhin unter `runs/sac_v1/`
(nicht versioniert, ca. 1,2 GB).

## Trainings-Setup

| Parameter | Wert |
|---|---|
| Code-Stand | Commit `982029a` („Reward stärker auf Laufen ausrichten“, 13.11.2026 11:27). Der Lauf startete laut Zeitstempel um 12:28 und lief durchgehend mit diesen Gewichten |
| Algorithmus | SAC (Stable-Baselines3), MLP 256×256, `learning_rate=3e-4`, `buffer_size=1'000'000`, `batch_size=256`, `gamma=0.99`, `tau=0.005`, `learning_starts=10'000` |
| Umgebungen | 1, Szene `flat`, Seed 0, Gerät CPU |
| Schritte | ca. 9,3 Mio. (Start 13.11. 12:28, Abbruch 14.11. ca. 07:54) |
| Steuerung | 50 Hz (`frame_skip=4` × 5 ms), Episode max. 1000 Schritte = 20 s |
| Boden | `plane` 20 × 20 m (ab ca. 20 m läuft er im Video „ins Schwarze“; der Boden ist physikalisch unendlich, wird aber nur 20 m weit gezeichnet) |

## Reward v1

```
r =  2.0  * v_x                 Vorwärtsgeschwindigkeit, NICHT begrenzt
   + 2.0                        Bonus fürs Nicht-Umfallen
   + 0.5  * up_z                Torso aufrecht (z-Komponente der Hochachse)
   - 0.05 * sum(a^2)            Energie
   - 0.2  * |v_y|               seitliches Abdriften
```

Umgefallen = Torso unter 0,75 m oder über 2,0 m über dem Boden.
Pro Schritt etwa: stehen 2,5 | gehen mit 1 m/s 4,5 | rennen mit 3 m/s 8,5.

Davor (Commit `e9e8903`) galt: `w_forward=1.25`, `w_healthy=5.0`, `w_upright=1.0`, `w_ctrl=0.1`.

## Was in den Videos zu sehen ist (Stand 9,0–9,2 Mio. Schritte)

- Er läuft rund **3 m/s** schnell, ein Mensch geht etwa 1,3–1,5 m/s.
- Der Oberkörper lehnt **nach hinten** und ist zur Seite gedreht.
- Der rechte Arm ist steif nach vorne gestreckt (Gegengewicht), der linke liegt am Körper. Die Arme schwingen nicht.
- Er macht kurze, schnelle Schritte mit fast gestreckten Knien und rutscht eher, als dass er geht.
- Er ist instabil: Nur etwa 40 % der Evaluations-Episoden dauern die vollen 20 s (Median-Reward ca. 3'800, Maximum ca. 7'300).

Grund: Der Reward belohnt fast nur Tempo (`2.0 * v_x` ohne Obergrenze). Wie er sich
bewegt, spielt kaum eine Rolle. SAC hat dafür eine eigene, unmenschliche Lösung
gefunden und kommt nach 9 Mio. Schritten nicht mehr davon weg.

## Achtung: zwei Trainingsprozesse gleichzeitig

Beim Abbruch liefen **zwei** `train.py --resume runs/sac_v1`-Prozesse parallel
(einer seit 13.11. 16:50, einer seit 14.11. 07:38). Beide schrieben in denselben
Ordner, also in dieselben `latest_model.zip`, Checkpoints, Videos und denselben
Replay-Buffer. Die Videos ab etwa 7,6 Mio. Schritten können deshalb von zwei
verschiedenen Modell-Ständen stammen. Das erklärt zum Teil, warum sich
aufeinanderfolgende Videos so stark unterscheiden (z. B. 9,0 Mio. läuft 10 s, 9,2 Mio. stürzt nach 4,5 s).

## Alte Modelle wieder ansehen

Beobachtung und Aktionen sind in v2 gleich geblieben (51 bzw. 20 Werte). Darum lassen sich
die Modelle mit dem aktuellen Code laden und abspielen, z. B.
`python evaluate.py archiv/2026-11-14_reward_v1_sac_v1 --model best`.
Die angezeigten **Reward-Werte** stammen dann aber vom neuen Reward v2. Vergleichbar
sind nur Distanz und Geschwindigkeit. Für die exakten v1-Rewards Commit `982029a` auschecken.
