# Archiv: Lauf `sac_v3g` (Reward v2.1, `w_upright=2`, `w_healthy=2`, `w_knee=1`), 17.–18.11.2026, gestoppt: Knie-Belohnung wirkt nicht, Lauf baut ab

Runde 3: Hybrid aus `sac_v3b` und `sac_v3d` (Steh-Bonus 2,0) plus der neue Knie-Term `w_knee=1`.
Er sollte im Schwungbein die Knie beugen und so vom Stelzengang wegkommen. Vergleichslauf mit
genau einer Änderung weniger: `sac_v3f` (läuft weiter). Gestoppt am 18.11.2026 bei 20,93 Mio. Schritten.

Übersicht aller Läufe: `../../EXPERIMENTE.md`, Abschnitte „Runde 3“ und „Vergleich 18.11.2026“.

## Inhalt dieses Ordners

| Datei | Inhalt |
|---|---|
| `videos/step_XXXXXXXX.mp4` | 105 Fortschritts-Videos, Schritt 0 bis 20,8 Mio., alle 200'000 Schritte (max. 10 s, 50 fps, gleicher Start, deterministische Policy) |
| `best_model.zip` | bestes Modell laut Evaluation (8'675'000 Schritte), **der beste Stand** |
| `final_model.zip` | Stand beim Stoppen (20'932'166 Schritte), langsam und dreht vom Kurs ab |
| `config.json` | Trainings-Parameter inkl. aller Reward-Gewichte (`reward_weights`) |
| `evaluations.npz` | Evaluationsdaten des ganzen Laufs |

Checkpoints, TensorBoard-Logs, Monitor-Daten und Replay-Buffer bleiben unter `runs_archiv/sac_v3g/` (nicht versioniert).

## Warum gestoppt

Messung: 10 Testläufe à max. 20 s, deterministische Policy, Seeds 0–9.

| | best_model (8,7 Mio.) | latest (20,9 Mio.) | final_model (20,93 Mio.) |
|---|---|---|---|
| Tempo | **1,28 m/s** | 0,66 m/s | 0,73 m/s |
| Ohne Sturz | 70 % | 80 % | 80 % |
| Distanz Ø in 20 s | 18,7 m | 12,4 m | 12,3 m |
| Neigung Ø | 8° | 5° | 7° |
| Knie-Umfang l / r | 1° / 8° | 1° / 1° | |
| `r_knee` pro Schritt | +0,01 | +0,00 | |
| Schritte pro s / Schrittlänge | 5,6 / 0,23 m | 5,5 / 0,08 m | |

Training-Episoden (mit Erkundungsrauschen), Ø Distanz und Anteil voller Episoden pro 4 Mio. Schritte:

| 0–4 | 4–8 | 8–12 | 12–16 | 16–20 | 20–21 Mio. |
|---|---|---|---|---|---|
| 3,2 m / 10 % | **11,3 m / 41 %** | 10,8 m / 38 % | 6,7 m / 24 % | 4,2 m / 24 % | 5,6 m / 32 % |

- **Der Knie-Term wurde nie genutzt.** `r_knee` liegt bei ca. 0,01 pro Schritt, möglich wären bis 2.
  Die Knie bleiben gestreckt (Umfang 1°). Der Lauf ohne Knie-Belohnung, `sac_v3f`, beugt das
  rechte Knie dagegen um 26°.
- **Er baut ab:** Ab ca. 10 Mio. Schritten wird er im Training deutlich schlechter. `latest` geht
  nur noch 0,66 m/s mit sehr kurzen Schritten (0,08 m), zu 28 % mit beiden Füssen am Boden, und
  dreht vom Kurs ab (`c_heading` −0,66 statt sonst ca. −0,1).

## Learning

- **Eine kleine, lineare Belohnung für eine riskante Bewegung wird nicht entdeckt.** 1° Kniebeugung
  bringt nur ca. 0,02, kostet aber Stabilität. Ein Sturz kostet dagegen den ganzen Steh-Bonus (2 pro
  Schritt bis zum Episodenende). Ohne einen stärkeren Anreiz (z. B. `w_knee=3`), eine Strafe für das
  gestreckte Standbein oder einen Start aus einem Lauf, der das Knie schon beugt
  (`--init-from runs/sac_v3f`), findet SAC diesen Weg nicht.
- Der zusätzliche Term hat das Lernen eher gestört: Gleiche Gewichte und gleicher Seed wie
  `sac_v3f`, aber deutlich schlechter.

---

# Lauf `sac_v3g`

Gestartet: 17.11.2026 00:02
Beschreibung: Runde 3: Hybrid + Knie-Belohnung im Schwung

Abweichungen vom Standard-Reward v2.1: `w_healthy=2`, `w_upright=2`, `w_knee=1`

Startbefehl: `python train.py --name sac_v3g --reward w_healthy=2,w_upright=2,w_knee=1`

| Einstellung | Wert |
|---|---|
| Algorithmus | SAC |
| Szene | flat |
| Umgebungen | 1 |
| Seed | 0 |
| Weitertrainiert von | - (frischer Start) |

## Reward-Gewichte

| Gewicht | Wert | Standard (v2.1) |
|---|---|---|
| `w_forward` | 3 | 3 |
| `v_target` | 1.3 | 1.3 |
| `w_overspeed` | 1 | 1 |
| `w_healthy` | **2** | 2.5 |
| `w_upright` | **2** | 1 |
| `upright_sigma` | 0.3 | 0.3 |
| `w_heading` | 0.5 | 0.5 |
| `w_angvel` | 0.005 | 0.005 |
| `w_ctrl` | 0.05 | 0.05 |
| `w_smooth` | 0.02 | 0.02 |
| `w_arm` | 0.3 | 0.3 |
| `w_air` | 10 | 10 |
| `air_target` | 0.3 | 0.3 |
| `w_flight` | 0.5 | 0.5 |
| `w_slip` | 0.2 | 0.2 |
| `w_lateral` | 0.2 | 0.2 |
| `w_knee` | **1** | 0 |
| `knee_target` | 1 | 1 |
| `min_up_z` | 0.5 | 0.5 |
| `min_height` | 0.75 | 0.75 |
| `max_height` | 2 | 2 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

_(nach dem Training ergänzen: Videos, Tempo, Haltung, Vergleich mit anderen Läufen)_
