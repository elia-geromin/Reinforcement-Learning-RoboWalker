# Lauf `ppo_mensch_p`

Gestartet: 15.12.2026 23:17
Beschreibung: Mensch Gelände 3: wie m, darf mehr Kraft brauchen und sich mehr vorlehnen

Abweichungen vom Standard-Reward v2.1: `w_forward=2`, `v_target=1.18`, `w_overspeed=2`, `w_healthy=1`, `w_upright=0.5`, `w_ctrl=0.02`, `w_smooth=0.05`, `w_arm=0`, `w_air=0`, `w_lateral=0.5`, `height_scan=1`, `friction_min=0.2`, `push_force=80`, `level_mix=0.6`, `curr_safe=1`, `drill_mix=0.4`, `stair_mix=0.5`, `w_clearance=0.5`, `gait_ref=1`, `action_scale=0.6`, `w_pose=1`, `w_jvel=0.25`, `w_phase=0.5`, `gait_lift=1`, `follow_line=1`, `rsi=0.5`

Startbefehl: `python train.py --name ppo_mensch_p --reward w_forward=2,v_target=1.18,w_overspeed=2,w_healthy=1,w_upright=0.5,w_ctrl=0.02,w_smooth=0.05,w_arm=0,w_air=0,w_lateral=0.5,height_scan=1,friction_min=0.2,push_force=80,level_mix=0.6,curr_safe=1,drill_mix=0.4,stair_mix=0.5,w_clearance=0.5,gait_ref=1,action_scale=0.6,w_pose=1,w_jvel=0.25,w_phase=0.5,gait_lift=1,follow_line=1,rsi=0.5`

| Einstellung | Wert |
|---|---|
| Algorithmus | PPO |
| Szene | terrain |
| Umgebungen | 16 |
| Seed | 0 |
| Weitertrainiert von | /Users/elia/Github/Reinforcement-Learning-RoboWalker/robowalker/runs/ppo_mensch_j |

## Reward-Gewichte

| Gewicht | Wert | Standard (v2.1) |
|---|---|---|
| `w_forward` | **2** | 3 |
| `v_target` | **1.18** | 1.3 |
| `w_overspeed` | **2** | 1 |
| `w_healthy` | **1** | 2.5 |
| `w_upright` | **0.5** | 1 |
| `upright_sigma` | 0.3 | 0.3 |
| `w_heading` | 0.5 | 0.5 |
| `w_angvel` | 0.005 | 0.005 |
| `w_ctrl` | **0.02** | 0.05 |
| `w_smooth` | **0.05** | 0.02 |
| `w_arm` | **0** | 0.3 |
| `w_air` | **0** | 10 |
| `air_target` | 0.3 | 0.3 |
| `w_flight` | 0.5 | 0.5 |
| `w_slip` | 0.2 | 0.2 |
| `w_lateral` | **0.5** | 0.2 |
| `w_knee` | 0 | 0 |
| `knee_target` | 1 | 1 |
| `min_up_z` | 0.5 | 0.5 |
| `min_height` | 0.75 | 0.75 |
| `max_height` | 2 | 2 |
| `height_scan` | **1** | 0 |
| `friction_min` | **0.2** | 0 |
| `friction_max` | 1.2 | 1.2 |
| `push_force` | **80** | 0 |
| `push_every` | 3 | 3 |
| `level_mix` | **0.6** | 0 |
| `curr_safe` | **1** | 0 |
| `drill_mix` | **0.4** | 0 |
| `stair_mix` | **0.5** | 0 |
| `w_clearance` | **0.5** | 0 |
| `clearance_target` | 0.08 | 0.08 |
| `gait_ref` | **1** | 0 |
| `gait_cycle` | 1 | 1 |
| `action_scale` | **0.6** | 0.4 |
| `w_pose` | **1** | 0 |
| `w_jvel` | **0.25** | 0 |
| `w_phase` | **0.5** | 0 |
| `gait_lift` | **1** | 0 |
| `follow_line` | **1** | 0 |
| `rsi` | **0.5** | 0 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

Beendet am 15./16.12.2026, Gelände-Runde 3 (Zwischenstufe oder Kontrolle); der beste Bot dieser Reihe ist `ppo_mensch_q`. Details: `EXPERIMENTE.md`, „Menschlicher Gang auf schwierigem Gelände“.
