# Archiv: Lauf `sac_v3c` (Reward v2.1, `w_upright=2`, `w_air=15`), 14.–16.11.2026, gestoppt: Reward Hacking im Ausfallschritt

Variante der Runde 2: wie `sac_v3b`, aber die Luftzeit-Belohnung von 10 auf 15 erhöht. Frage
war, ob er mit stärker belohnten Schritten längere Schritte macht und dadurch schneller wird.
Ergebnis: Gegenteil. Er lernte, in Schrittstellung stehen zu bleiben, und kam erst sehr spät
und langsam ins Gehen. Gestoppt am 16.11.2026 bei 16,1 Mio. Schritten.

Parallel liefen: `sac_v3b`, `sac_v3d`, `sac_v3e` (Runde 2) und `sac_v3` (ebenfalls gestoppt,
siehe `../2026-11-16_reward_v2.1_sac_v3/`). Übersicht aller Läufe: `../../EXPERIMENTE.md`.

## Inhalt dieses Ordners

| Datei | Inhalt |
|---|---|
| `videos/step_XXXXXXXX.mp4` | 81 Fortschritts-Videos, Schritt 0 bis 16,0 Mio., alle 200'000 Schritte (max. 10 s, 50 fps, gleicher Start, deterministische Policy) |
| `best_model.zip` | bestes Modell laut Evaluation (16'100'000 Schritte) |
| `final_model.zip` | Stand beim Stoppen (16'100'133 Schritte) |
| `config.json` | Trainings-Parameter inkl. aller Reward-Gewichte (`reward_weights`) |
| `evaluations.npz` | Evaluationsdaten des ganzen Laufs |

Checkpoints, TensorBoard-Logs, Monitor-Daten und Replay-Buffer bleiben unter `runs_archiv/sac_v3c/` (nicht versioniert).

## Warum gestoppt

Messung: `best_model`, 10 Testläufe à max. 20 s, deterministische Policy, Seeds 0–9.
Zum Vergleich die anderen Läufe der Runde 2 am selben Abend:

| | `sac_v3c` (16,1 Mio.) | `sac_v3b` (11,6 Mio.) | `sac_v3d` (12,25 Mio.) | `sac_v3e` (15,7 Mio.) |
|---|---|---|---|---|
| Tempo | **0,75 m/s** | 1,25 m/s | 1,33 m/s | 1,09 m/s |
| Ohne Sturz | 90 % | 100 % | 100 % | 100 % |
| Distanz Ø in 20 s | 13,6 m | 25,0 m | 26,6 m | 21,7 m |
| Neigung Ø | 4° | 4° | 3° | 4° |

Training-Episoden (mit Erkundungsrauschen), Ø Distanz pro 2 Mio. Schritte:

| 0–2 | 2–4 | 4–6 | 6–8 | 8–10 | 10–12 | 12–14 | 14–16 | 16+ Mio. |
|---|---|---|---|---|---|---|---|---|
| 0,7 m | 0,8 m | 1,0 m | 0,6 m | 0,6 m | 1,0 m | 2,4 m | 3,6 m | 2,7 m |

`sac_v3b`, `sac_v3d` und `sac_v3e` lagen ab 2–4 Mio. Schritten bei 10–13 m. Im neuesten
Video (16,0 Mio.) steht `sac_v3c` im Ausfallschritt mit weit gespreizten Beinen und kommt in
10 s nur 0,4 m weit.

## Learning

**Zu viel Luftzeit-Belohnung führt zu Reward Hacking.** `w_air` belohnt, dass ein Fuss bis zu
`air_target` in der Luft ist. Mit 15 statt 10 lohnt es sich, das stehend in Schrittstellung
zu erreichen, statt echte Schritte zu riskieren. Zusammen mit `sac_v3a` (halbierte Formung,
er bleibt stehen) zeigt das: Der Standardwert `w_air=10` liegt in einem guten Bereich, beide
Richtungen schaden.

## Altes Modell ansehen

`python evaluate.py archiv/2026-11-16_reward_v2.1c_sac_v3c --model best`
(die Gewichte werden aus `config.json` gelesen).

---

*Ab hier: die beim Start automatisch erzeugte Beschreibung des Laufs inkl. Beobachtungen.*

# Lauf `sac_v3c`

Gestartet: 14.11.2026 16:18
Beschreibung: Runde 2: wie v3b, Luftzeit-Belohnung 15 statt 10

Abweichungen vom Standard-Reward v2.1: `w_upright=2`, `w_air=15`

Startbefehl: `python train.py --name sac_v3c --reward w_upright=2,w_air=15`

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
| `w_air` | **15** | 10 |
| `air_target` | 0.3 | 0.3 |
| `w_flight` | 0.5 | 0.5 |
| `w_slip` | 0.2 | 0.2 |
| `w_lateral` | 0.2 | 0.2 |
| `min_up_z` | 0.5 | 0.5 |
| `min_height` | 0.75 | 0.75 |
| `max_height` | 2 | 2 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

Hinweis: Der Lauf wurde am 14.11. um 16:18 zweimal gestartet. `final_model.zip` vom 14.11. 16:18 stammte vom ersten, sofort abgebrochenen Start. Beim Stoppen am 16.11. wurde es mit dem aktuellen Stand überschrieben.

### Zwischenstand 15.11.2026, ca. 0,95 Mio. Schritte

- best_model (0,78 Mio.): 0 von 10 ohne Sturz, Sturz nach Ø 3,1 s, 0,6 m, Neigung 8°.
- Noch in der Fall-Phase. Zum Vergleich: `sac_v3b` hielt sich bei 0,95 Mio. in der Evaluation ebenfalls nur ca. 90 Schritte, `sac_v3c` ca. 120. Also im Plan.

### Abschluss 16.11.2026, 16,1 Mio. Schritte – gestoppt und archiviert

- best_model (16,1 Mio.): 9 von 10 ohne Sturz, Ø 13,6 m in 20 s, **0,75 m/s**, Neigung Ø 4°.
- final_model (16,1 Mio., beim Stoppen neu gespeichert und damit nicht mehr veraltet): 5 von 10 ohne Sturz, Ø 9,5 m, 0,71 m/s.
- Training-Episoden Ø Distanz pro 2 Mio. Schritte: 0,7 → 0,8 → 1,0 → 0,6 → 0,6 → 1,0 → 2,4 → 3,6 → **2,7 m**. Er stand also rund 12 Mio. Schritte lang fast still und kam erst spät langsam in Gang. Die anderen Läufe der Runde 2 schafften ab 2–4 Mio. Schritten 10–13 m.
- Im Video (16,0 Mio.): steht im **Ausfallschritt** mit weit gespreizten Beinen, vorderes Bein gestreckt, und bewegt sich in 10 s nur 0,4 m.
- Grund fürs Stoppen: deutlich langsamster Lauf der Runde 2 (0,75 m/s gegenüber 1,09–1,33 m/s bei `sac_v3b`/`d`/`e`) nach der höchsten Schrittzahl.
- Deutung: Die verstärkte Luftzeit-Belohnung (`w_air=15`) belohnt, einen Fuss lange in der Luft zu halten. Am sichersten erreicht er das stehend in der Schrittstellung statt durch echte Schritte. Das ist ein Fall von **Reward Hacking**. Zu viel Luftzeit-Belohnung schadet also genauso wie zu wenig (`sac_v3a`).
