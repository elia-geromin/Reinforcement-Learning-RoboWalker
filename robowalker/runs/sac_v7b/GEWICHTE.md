# Lauf `sac_v7b`

Gestartet: 09.12.2026 15:57
Beschreibung: Runde 7: ab v6b best + Reibung 0,25-1,2 und Stösse 80 N, mit Schutz

Abweichungen vom Standard-Reward v2.1: `w_forward=5`, `w_upright=2`, `height_scan=1`, `friction_min=0.25`, `push_force=80`, `level_mix=0.3`, `curr_safe=1`

Startbefehl: `python train.py --name sac_v7b --reward w_forward=5,w_upright=2,height_scan=1,friction_min=0.25,push_force=80,level_mix=0.3,curr_safe=1`

| Einstellung | Wert |
|---|---|
| Algorithmus | SAC |
| Szene | terrain |
| Umgebungen | 1 |
| Seed | 0 |
| Weitertrainiert von | /Users/elia/Github/Reinforcement-Learning-RoboWalker/robowalker/runs/sac_v6b/best_model.zip |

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
| `friction_min` | **0.25** | 0 |
| `friction_max` | 1.2 | 1.2 |
| `push_force` | **80** | 0 |
| `push_every` | 3 | 3 |
| `level_mix` | **0.3** | 0 |
| `curr_safe` | **1** | 0 |
| `w_clearance` | 0 | 0 |
| `clearance_target` | 0.08 | 0.08 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

Gestoppt am 09.12.2026 bei 5,75 Mio. Schritten. `best_model` (0,33 Mio.) ist der beste SAC-Allrounder: 61 (5 Versuche), 59 (20 Versuche). Ab 2,65 Mio. hing der Lauf in einer Rücksprung-Schleife. Details: `EXPERIMENTE.md`, „Runde 7“.
