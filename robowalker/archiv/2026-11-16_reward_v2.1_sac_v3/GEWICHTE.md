# Archiv: Lauf `sac_v3` (Basis Reward v2.1), 14.–16.11.2026, gestoppt: wurde nach ca. 6 Mio. Schritten wieder schlechter

Erster Lauf mit dem korrigierten Reward v2.1, ohne Abweichungen. Er lernte stabil zu gehen
und erreichte bei ca. 9 Mio. Schritten das Zieltempo von 1,3 m/s. Danach baute er ab und
stand am Schluss meist nur noch. Gestoppt am 16.11.2026 bei 12,4 Mio. Schritten.

Parallel liefen: `sac_v3b` (`w_upright=2`, bester Lauf), `sac_v3c` (ebenfalls gestoppt,
siehe `../2026-11-16_reward_v2.1c_sac_v3c/`), `sac_v3d`, `sac_v3e`.
Übersicht aller Läufe: `../../EXPERIMENTE.md`.

## Inhalt dieses Ordners

| Datei | Inhalt |
|---|---|
| `videos/step_XXXXXXXX.mp4` | 63 Fortschritts-Videos, Schritt 0 bis 12,4 Mio., alle 200'000 Schritte (max. 10 s, 50 fps, gleicher Start, deterministische Policy) |
| `best_model.zip` | bestes Modell laut Evaluation (8'950'000 Schritte), **der gute Stand** |
| `final_model.zip` | Stand beim Stoppen (12'430'178 Schritte), steht meist still |
| `config.json` | Trainings-Parameter inkl. aller Reward-Gewichte (`reward_weights`) |
| `evaluations.npz` | Evaluationsdaten des ganzen Laufs |

Checkpoints, TensorBoard-Logs, Monitor-Daten und Replay-Buffer bleiben unter `runs_archiv/sac_v3/` (nicht versioniert).

## Warum gestoppt

Messung: 10 Testläufe à max. 20 s, deterministische Policy, Seeds 0–9.

| | best_model (8,95 Mio.) | final_model (12,43 Mio.) |
|---|---|---|
| Tempo | **1,29 m/s** | 0,01 m/s |
| Ohne Sturz | 90 % | 60 % |
| Distanz Ø in 20 s | 23,3 m | 0,1 m |
| Neigung Ø | 6° | 11° |

Training-Episoden (mit Erkundungsrauschen), Ø Distanz pro 2 Mio. Schritte:

| 0–2 | 2–4 | 4–6 | 6–8 | 8–10 | 10–12 | 12–14 Mio. |
|---|---|---|---|---|---|---|
| 1,2 m | 12,0 m | **13,7 m** | 12,6 m | 8,0 m | 6,5 m | 5,3 m |

Am Schluss wechselten die Videos zwischen Gehen (12 m in 10 s) und Stehen mit vorgestelltem
Bein. Die Läufe mit `w_upright=2` (`sac_v3b`, `sac_v3d`, `sac_v3e`) sind bei gleicher
Schrittzahl stabiler und gleich schnell oder schneller. Weitertrainieren lohnt sich nicht.

## Learning

**Ein Lauf kann wieder schlechter werden.** SAC hat nach dem Höhepunkt bei 4–9 Mio. Schritten
die Gehbewegung teilweise wieder verlernt und fiel ins bekannte Steh-Optimum zurück. Darum ist
das automatisch gesicherte `best_model.zip` wichtig, und ein Lauf sollte gestoppt werden, wenn
die Distanz über mehrere Millionen Schritte sinkt. Die doppelte Aufrecht-Belohnung (`sac_v3b`)
macht das Gehen nicht nur früher, sondern offenbar auch dauerhafter stabil.

## Altes Modell ansehen

`python evaluate.py archiv/2026-11-16_reward_v2.1_sac_v3 --model best`
(die Gewichte werden aus `config.json` gelesen).

---

*Ab hier: die beim Start automatisch erzeugte Beschreibung des Laufs inkl. Beobachtungen.*

# Lauf `sac_v3`

Gestartet: 14.11.2026 10:22
Beschreibung: Basis Reward v2.1 (Korrektur nach sac_v2)

Abweichungen vom Standard-Reward v2.1: keine (Standard v2.1)

Startbefehl: `python train.py --name sac_v3`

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
| `w_upright` | 1 | 1 |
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

### Zwischenstand 14.11.2026, ca. 1,6 Mio. Schritte

- Lässt sich nach vorne **fallen**: macht 2–3 hastige Schritte (ca. 4,8 Schritte/s) und stürzt nach Ø 2,8 s.
- Kein einziger Testlauf ohne Sturz (0 von 10), Distanz Ø 1,9 m, Tempo ca. 0,65 m/s.
- Hat das Gleichgewicht noch nicht gelernt; langsamster der drei Läufe (lief mit mehreren PyTorch-Threads und wurde von den anderen gebremst).

### Zwischenstand 14.11.2026, ca. 1,9 Mio. Schritte – macht Fortschritte

- Hält sich deutlich länger: Episodenlänge in der Evaluation von ca. 160 auf 311 Schritte gestiegen (1,78 → 1,90 Mio.).
- best_model (1,90 Mio.): Ø 6,7 s bis zum Sturz (vorher 2,8 s), Ø 3,9 m, ca. 0,57 m/s, Neigung Ø 7°. Weiterhin 0 von 10 ohne Sturz.
- Im Bild: geht jetzt aufrecht mit echten Schritten statt nach vorne zu fallen, Arme leicht angewinkelt.
- Liegt bei der Schrittzahl ca. 0,5 Mio. hinter den anderen beiden zurück.

### Zwischenstand 15.11.2026, ca. 2,4 Mio. Schritte – hat aufgeholt

- best_model (2,30 Mio.): **10 von 10 ohne Sturz**, Ø 16,3 m in 20 s, ca. 0,81 m/s, Neigung Ø 4°.
- Im Bild: geht aufrecht mit regelmässigen Schritten, Arme leicht angewinkelt.
- Ab ca. 2,3 Mio. erreicht er in der Evaluation regelmässig die vollen 1000 Schritte (mit Ausreissern).
- Folgerung: Auch ohne doppelte Aufrecht-Belohnung lernt er stabiles Gehen, nur ca. 0,5–1 Mio. Schritte später als `sac_v3b`.

### Abschluss 16.11.2026, 12,4 Mio. Schritte – gestoppt und archiviert

- **Bester Stand bei ca. 9 Mio.:** best_model (8,95 Mio.): 9 von 10 ohne Sturz, Ø 23,3 m in 20 s, **1,29 m/s** (= Zieltempo 1,3), Neigung Ø 6°.
- **Danach schlechter geworden:** Training-Episoden Ø Distanz pro 2 Mio. Schritte: 12,0 m (2–4 Mio.) → **13,7 m (4–6 Mio.)** → 12,6 → 8,0 → 6,5 → **5,3 m (12–14 Mio.)**.
- final_model (12,43 Mio.): steht praktisch still, **0,01 m/s**, Ø 0,1 m in 20 s, 6 von 10 ohne Sturz, Neigung 11°.
- Videos ab ca. 11,6 Mio.: abwechselnd 12 m in 10 s und Stehen mit vorgestelltem Bein (0 m). Das neueste (12,4 Mio.) zeigt Stehen.
- Grund fürs Stoppen: Der Lauf baut seit ca. 6 Mio. Schritten ab. `sac_v3b`, `sac_v3d` und `sac_v3e` (gleiche Basis mit `w_upright=2`) sind stabiler und ebenso schnell oder schneller. Das best_model ist gesichert.
