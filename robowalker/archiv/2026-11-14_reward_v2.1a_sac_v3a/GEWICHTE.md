# Archiv: Lauf `sac_v3a` (Reward v2.1, Variante „weniger Formung“), 14.11.2026, gestoppt: lernte nur Stehen

Die Variante sollte prüfen, ob die vielen Formungs-Terme das Lernen bremsen. Dafür wurden
Arm-Strafe, Luftzeit-Belohnung und Rutsch-Strafe halbiert. Ergebnis: Er lernte nicht
schneller zu gehen, sondern blieb stehen. Nach ca. 2,5 Mio. Schritten wurde der Lauf
gestoppt, um die CPU für neue Varianten (`sac_v3c`, `sac_v3d`, `sac_v3e`) frei zu machen.

Parallel liefen: `sac_v3` (Basis v2.1) und `sac_v3b` (`w_upright=2`, bester Lauf).
Übersicht aller Läufe: `../../EXPERIMENTE.md`.

## Inhalt dieses Ordners

| Datei | Inhalt |
|---|---|
| `videos/step_XXXXXXXX.mp4` | 13 Fortschritts-Videos, Schritt 0 bis 2,4 Mio., alle 200'000 Schritte (max. 10 s, 50 fps, gleicher Start, deterministische Policy) |
| `best_model.zip` | bestes Modell laut Evaluation (2'425'000 Schritte) |
| `final_model.zip` | Stand beim Stoppen (ca. 2,5 Mio. Schritte) |
| `config.json` | Trainings-Parameter inkl. aller Reward-Gewichte (`reward_weights`) |
| `evaluations.npz` | Evaluationsdaten des ganzen Laufs |

Checkpoints, TensorBoard-Logs und Replay-Buffer bleiben unter `runs_archiv/sac_v3a/` (nicht versioniert).

## Warum gestoppt

| | 2,1 Mio. | 2,5 Mio. |
|---|---|---|
| Tempo (best_model, 10 × 20 s) | 0,08 m/s | 0,16 m/s |
| Ohne Sturz | 70 % | 100 % |
| Distanz Ø in 20 s | 1,2 m | 3,3 m |

Er steht stabil mit leicht gebeugten Knien und trippelt kaum merklich vorwärts. `sac_v3b`
ging im gleichen Zeitraum von 0,58 auf 0,69 m/s. Fortschritt Richtung Gehen ist zu langsam.

## Learning

**Die Formungs-Terme sind nicht das Hindernis, sondern helfen beim Gehen.** Vor allem die
Luftzeit-Belohnung (`w_air`) ist das, was Schritte überhaupt lohnend macht. Halbiert man sie,
ist „stabil stehen und den Steh-Bonus kassieren“ ein bequemes lokales Optimum: Pro Schritt
gibt es `w_healthy` + Aufrecht-Bonus, ohne Risiko zu stürzen. Ein Schritt bringt kurzfristig
mehr Sturzrisiko als Belohnung. Folgerung für neue Varianten: Schritte eher **stärker**
belohnen bzw. Stehen **weniger** attraktiv machen, nicht die Formung abschwächen.

## Altes Modell ansehen

`python evaluate.py archiv/2026-11-14_reward_v2.1a_sac_v3a --model best`
(die Gewichte werden aus `config.json` gelesen).

---

*Ab hier: die beim Start automatisch erzeugte Beschreibung des Laufs inkl. Beobachtungen.*

## Lauf `sac_v3a`

Gestartet: 14.11.2026 10:30
Beschreibung: v2.1, Formungs-Terme Arme/Luftzeit/Rutschen halbiert

Abweichungen vom Standard-Reward v2.1: `w_arm=0.15`, `w_air=5`, `w_slip=0.1`

Startbefehl: `python train.py --name sac_v3a --reward w_arm=0.15,w_air=5,w_slip=0.1`

| Einstellung | Wert |
|---|---|
| Algorithmus | SAC |
| Szene | flat |
| Umgebungen | 1 |
| Seed | 0 |
| Weitertrainiert von | - (frischer Start) |

### Reward-Gewichte

| Gewicht | Wert | Standard (v2.1) |
|---|---|---|
| `w_forward` | 3 | 3 |
| `v_target` | 1.3 | 1.3 |
| `w_overspeed` | 1 | 1 |
| `w_healthy` | 2.5 | 2.5 |
| `w_upright` | 1 | 1 |
| `upright_sigma` | 0.3 | 0.3 |
| `w_heading` | 0.5 | 0.5 |
| `w_angvel` | 0.005 | 0.005 |
| `w_ctrl` | 0.05 | 0.05 |
| `w_smooth` | 0.02 | 0.02 |
| `w_arm` | **0.15** | 0.3 |
| `w_air` | **5** | 10 |
| `air_target` | 0.3 | 0.3 |
| `w_flight` | 0.5 | 0.5 |
| `w_slip` | **0.1** | 0.2 |
| `w_lateral` | 0.2 | 0.2 |
| `min_up_z` | 0.5 | 0.5 |
| `min_height` | 0.75 | 0.75 |
| `max_height` | 2 | 2 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

### Beobachtungen

#### Zwischenstand 14.11.2026, ca. 2,1 Mio. Schritte

- **Steht** meist an Ort und Stelle, beide Arme nach vorne gestreckt, macht kaum Schritte.
- Stabil: 70 % der Testläufe ohne Sturz (best_model), aber nur Ø 1,2 m in 20 s (ca. 0,1 m/s).
- Weniger Formung hat also nicht schneller zum Gehen geführt, sondern zum Stehenbleiben.

#### Zwischenstand 14.11.2026, ca. 2,5 Mio. Schritte

- best_model (2,43 Mio.): 10 von 10 ohne Sturz, aber nur Ø 3,3 m in 20 s (ca. 0,16 m/s), Neigung Ø 5°.
- Im Bild: steht mit leicht gebeugten Knien und trippelt kaum merklich vorwärts. Tempo leicht gestiegen (0,08 → 0,16 m/s), aber immer noch weit vom Gehen entfernt.
- Video bei 2,4 Mio.: Sturz nach 1 s (Trainingsschwankung).
