# Lauf `sac_v4a`

Gestartet: 18.11.2026 16:02
Beschreibung: Runde 4: Gelände + Höhenkarte, ab v3e 37,2 Mio.

Abweichungen vom Standard-Reward v2.1: `w_forward=5`, `w_upright=2`, `height_scan=1`

Startbefehl: `python train.py --name sac_v4a --reward w_forward=5,w_upright=2,height_scan=1`

| Einstellung | Wert |
|---|---|
| Algorithmus | SAC |
| Szene | terrain |
| Umgebungen | 1 |
| Seed | 0 |
| Weitertrainiert von | /Users/elia/Github/Reinforcement-Learning-RoboWalker/robowalker/runs/sac_v3e/checkpoints/model_37200000_steps.zip |

## Reward-Gewichte

| Gewicht | Wert | Standard (v2.1) |
|---|---|---|
| `w_forward` | **5** | 3 |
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
| `w_knee` | 0 | 0 |
| `knee_target` | 1 | 1 |
| `min_up_z` | 0.5 | 0.5 |
| `min_height` | 0.75 | 0.75 |
| `max_height` | 2 | 2 |
| `height_scan` | **1** | 0 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

Beendet am 20.11.2026 bei 10,5 Mio. Schritten. Allrounder 57: klar besser als die blinden Bots, schafft aber Treppe und Rampe nicht. Details: `EXPERIMENTE.md`, „Bewertung 20.11.2026“ und „Runde 5“.
