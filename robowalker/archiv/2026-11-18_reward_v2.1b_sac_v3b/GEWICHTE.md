# Archiv: Lauf `sac_v3b` (Reward v2.1, `w_upright=2`), 14.–18.11.2026, gestoppt: seit 20 Mio. Schritten keine Verbesserung, deterministisch zuletzt nur Stehen

Erste Variante von v2.1 mit verdoppelter Aufrecht-Belohnung (`w_upright=2`). Lange der stabilste
Lauf und Grundlage aller weiteren Varianten (Runde 2 und 3). Gestoppt am 18.11.2026 bei 40,81 Mio.
Schritten, um Rechenleistung für das Gelände-Training (Runde 4) frei zu machen.

Übersicht aller Läufe: `../../EXPERIMENTE.md`.

## Inhalt dieses Ordners

| Datei | Inhalt |
|---|---|
| `videos/step_XXXXXXXX.mp4` | 205 Fortschritts-Videos, Schritt 0 bis 40,8 Mio., alle 200'000 Schritte (max. 10 s, 50 fps, gleicher Start, deterministische Policy) |
| `best_model.zip` | bestes Modell laut Evaluation (19'700'000 Schritte), **der gute Stand** |
| `final_model.zip` | Stand beim Stoppen (40'809'813 Schritte), steht nur |
| `config.json` | Trainings-Parameter inkl. aller Reward-Gewichte (`reward_weights`) |
| `evaluations.npz` | Evaluationsdaten des ganzen Laufs |

Checkpoints, TensorBoard-Logs, Monitor-Daten und Replay-Buffer liegen unter `runs_archiv/sac_v3b/` (nicht versioniert).

## Warum gestoppt

Messung: 10 Testläufe à max. 20 s, deterministische Policy, Seeds 0–9.

| | best_model (19,7 Mio.) | latest (39,6 Mio., Messung 18.11. früh) | final_model (40,81 Mio.) |
|---|---|---|---|
| Tempo | **1,26 m/s** | 1,27 m/s | 0,02 m/s |
| Ohne Sturz | 100 % | 80 % | 100 % (steht) |
| Distanz Ø in 20 s | 25,3 m | 20,6 m | 0,4 m |
| Neigung Ø | 4° | 9° | 8° |

Training-Episoden (mit Erkundungsrauschen), Ø Distanz und Anteil voller Episoden pro 5 Mio. Schritte:

| 0–5 | 5–10 | 10–15 | 15–20 | 20–25 | 25–30 | 30–35 | 35–40 | 40–41 Mio. |
|---|---|---|---|---|---|---|---|---|
| 2,5 m / 10 % | 9,7 m / 51 % | 10,7 m / 61 % | **12,0 m / 67 %** | 10,0 m / 62 % | 9,3 m / 66 % | 10,0 m / 64 % | 9,6 m / 68 % | 13,7 m / 71 % |

Mit Erkundungsrauschen geht er im Training weiterhin, die deterministische Policy kippt aber
zwischen Gehen und Stehen hin und her (am 18.11. um 13:52 und beim Stoppen: nur Stehen). Seit
19,7 Mio. Schritten kein besseres Modell. Auf Gelände (Szenentest 18.11.) fällt er beim ersten Hindernis.

## Learning

- `w_upright=2` war der wichtigste Schritt zu stabilem Gehen (alle späteren guten Läufe bauen darauf auf).
- Langes Weitertrainieren ohne Änderung bringt nichts mehr: nach ca. 20 Mio. Schritten Plateau,
  danach schwankt die deterministische Policy stark (wie `sac_v3`, `sac_v3d`). Den guten Stand
  sichern `best_model` bzw. die Checkpoints.

---

# Lauf `sac_v3b`

Gestartet: 14.11.2026 10:31
Beschreibung: v2.1, Aufrecht-Belohnung verdoppelt

Abweichungen vom Standard-Reward v2.1: `w_upright=2`

Startbefehl: `python train.py --name sac_v3b --reward w_upright=2`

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
| `w_healthy` | 2.5 | 2.5 |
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

### Zwischenstand 14.11.2026, ca. 2,0 Mio. Schritte – bisher bester Lauf

- **Geht** aufrecht und gleichmässig vorwärts, Oberkörper fast senkrecht (Ø 5° Neigung), Arme hängen locker, abwechselnde Schritte.
- best_model (2,02 Mio.): 90 % der Testläufe ohne Sturz, Ø 10,6 m in 20 s, Tempo ca. 0,58 m/s (Ziel 1,3 m/s).
- Video bei 2,0 Mio.: 10 s durchgehend gehend.
- `latest_model` bei 2,10 Mio. war kurzzeitig schlechter (stürzt nach 1,6 s) – typische SAC-Schwankung, das Training selbst lag weiterhin bei ca. 60 % sturzfreien Episoden. Für Auswertungen best_model verwenden.

### Zwischenstand 14.11.2026, ca. 2,5 Mio. Schritte – weiterhin bester Lauf

- best_model (2,43 Mio., neuer Bestwert in der Evaluation: 5'379, volle 1000 Schritte): **10 von 10** ohne Sturz, Ø 13,8 m in 20 s, ca. **0,69 m/s** (vorher 0,58), Neigung Ø 4°.
- Im Bild: gleichmässiges Gehen mit abwechselnden Schritten, Arme schwingen leicht gegengleich mit.
- Schwankt im Training noch stark (Evaluation 2,40 Mio.: Sturz nach 2 s, 2,43 Mio.: 20 s), `latest_model` bei 2,48 Mio.: 7 von 10 ohne Sturz, 0,55 m/s. Videos bei 2,2 und 2,4 Mio. zeigen frühe Stürze.

### Zwischenstand 15.11.2026, ca. 3,5 Mio. Schritte

- best_model (3,48 Mio., Evaluation 5'965, neuer Bestwert): 9 von 10 ohne Sturz, Ø 16,2 m in 20 s (Ø 18,2 s), ca. **0,89 m/s** (schnellster der aktuellen Läufe), Neigung Ø 5°.
- Im Bild: längere Schritte als vorher, Arme schwingen gegengleich.
- Evaluation schwankt weiter stark (z. B. 3,375 Mio.: Ø 259 Schritte, 3,425 Mio.: 1000).
- Training lief vom 14.11. abends bis 15.11. ca. 14 Uhr nur mit ca. 20'000–25'000 Schritten pro Stunde (siehe EXPERIMENTE.md).
