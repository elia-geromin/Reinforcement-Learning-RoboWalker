# Archiv: Lauf `sac_v3d` (Reward v2.1, `w_upright=2`, `w_healthy=1.5`), 14.–18.11.2026, gestoppt: seit 12 Mio. Schritten keine Verbesserung mehr

Variante von `sac_v3b` mit tieferem Steh-Bonus (2,5 → 1,5), damit sich Tempo relativ mehr lohnt.
Er war lange der schnellste Lauf (best_model bei 12,25 Mio.: 1,33 m/s, 100 % ohne Sturz).
Danach kam in 25 Mio. Schritten kein besseres Modell mehr, die deterministische Policy wurde
unzuverlässig. Gestoppt am 18.11.2026 bei 37,26 Mio. Schritten.

Parallel liefen: `sac_v3b`, `sac_v3e` (inzwischen bester, 1,44 m/s), `sac_v3f` und `sac_v3g`
(ebenfalls gestoppt, siehe `../2026-11-18_reward_v2.1g_sac_v3g/`).
Übersicht aller Läufe: `../../EXPERIMENTE.md`, Abschnitt „Vergleich 18.11.2026“.

## Inhalt dieses Ordners

| Datei | Inhalt |
|---|---|
| `videos/step_XXXXXXXX.mp4` | 187 Fortschritts-Videos, Schritt 0 bis 37,2 Mio., alle 200'000 Schritte (max. 10 s, 50 fps, gleicher Start, deterministische Policy) |
| `best_model.zip` | bestes Modell laut Evaluation (12'250'000 Schritte), **der gute Stand** |
| `final_model.zip` | Stand beim Stoppen (37'258'681 Schritte), steht oft nur |
| `config.json` | Trainings-Parameter inkl. aller Reward-Gewichte (`reward_weights`) |
| `evaluations.npz` | Evaluationsdaten des ganzen Laufs |

Checkpoints, TensorBoard-Logs, Monitor-Daten und Replay-Buffer bleiben unter `runs_archiv/sac_v3d/` (nicht versioniert).

## Warum gestoppt

Messung: 10 Testläufe à max. 20 s, deterministische Policy, Seeds 0–9.

| | best_model (12,25 Mio.) | latest (37,22 Mio.) | final_model (37,26 Mio.) |
|---|---|---|---|
| Tempo | **1,33 m/s** | 1,30 m/s | 0,22 m/s |
| Ohne Sturz | 100 % | 90 % | 50 % |
| Distanz Ø in 20 s | 26,6 m | 23,6 m | 2,3 m |
| Neigung Ø | 3° | 6° | 17° |
| Knie-Umfang l / r | 1° / 9° | 1° / 1° | |
| Schritte pro s | 8,1 | 8,9 | |

Training-Episoden (mit Erkundungsrauschen), Ø Distanz und Anteil voller Episoden pro 4 Mio. Schritte:

| 0–4 | 4–8 | 8–12 | 12–16 | 16–20 | 20–24 | 24–28 | 28–32 | 32–36 | 36–37 Mio. |
|---|---|---|---|---|---|---|---|---|---|
| 3,6 m / 15 % | 7,0 m / 25 % | 11,8 m / 44 % | **13,8 m / 52 %** | 11,5 m / 47 % | 11,8 m / 48 % | 11,6 m / 46 % | 12,8 m / 51 % | 13,6 m / 55 % | 13,8 m / 55 % |

Im Training bleibt er also seit ca. 12 Mio. Schritten auf einem Plateau. Die deterministische
Policy springt aber zwischen gutem Gehen und Stehen hin und her: `latest` und `final_model`,
nur 40'000 Schritte auseinander, liegen bei 1,30 bzw. 0,22 m/s. Der Eval-Score schwankte zuletzt
zwischen 98 und 5957. Beim Stoppen war `sac_v3e` deutlich besser (1,44 m/s, 100 % ohne Sturz).

## Learning

- Ein tieferer Steh-Bonus macht schneller, aber auch fragiler. Die Trippelschritte (8–9 pro s,
  0,14–0,16 m) halten das Gleichgewicht, lassen aber kaum Spielraum für mehr Tempo.
- Wie bei `sac_v3`: Ein früher guter Stand kann wieder verloren gehen. Darum sichern `best_model`
  und die Checkpoints den guten Stand. Weitertrainieren lohnt sich ohne Änderung am Reward nicht.

---

# Lauf `sac_v3d`

Gestartet: 14.11.2026 16:18
Beschreibung: Runde 2: wie v3b, Steh-Bonus 1.5 statt 2.5

Abweichungen vom Standard-Reward v2.1: `w_healthy=1.5`, `w_upright=2`

Startbefehl: `python train.py --name sac_v3d --reward w_healthy=1.5,w_upright=2`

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
| `w_healthy` | **1.5** | 2.5 |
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
| `min_up_z` | 0.5 | 0.5 |
| `min_height` | 0.75 | 0.75 |
| `max_height` | 2 | 2 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

_(nach dem Training ergänzen: Videos, Tempo, Haltung, Vergleich mit anderen Läufen)_

### Zwischenstand 15.11.2026, ca. 0,95 Mio. Schritte

- best_model (0,93 Mio.): 8 von 10 ohne Sturz, Ø 7,1 m in 20 s (ca. 0,41 m/s), Neigung 5°.
- Im Bild: steht aufrecht mit nach vorne gestreckten Armen und schiebt sich mit kleinen Schritten vorwärts.
- Hat sehr früh stabiles Stehen gelernt (wie `sac_v3a`), die anderen Läufe fielen bei dieser Schrittzahl noch nach ca. 2 s. Kommt aber schon etwas vorwärts. Beobachten, ob er im Steh-Optimum hängen bleibt.
