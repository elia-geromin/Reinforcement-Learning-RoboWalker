# Lauf `ppo_mensch_c`

Gestartet: 15.12.2026 21:05
Beschreibung: Mensch: wie a + Reibung 0,4-1,2 und Stösse 80 N

Abweichungen vom Standard-Reward v2.1: `w_forward=2`, `v_target=1.18`, `w_overspeed=2`, `w_healthy=1`, `w_smooth=0.05`, `w_arm=0`, `w_air=0`, `w_lateral=0.5`, `friction_min=0.4`, `push_force=80`, `gait_ref=1`, `w_pose=3`, `w_jvel=0.5`, `w_phase=1`, `rsi=0.7`

Startbefehl: `./start_mensch.sh ppo_mensch_c`

| Einstellung | Wert |
|---|---|
| Algorithmus | PPO |
| Szene | flat |
| Umgebungen | 16 |
| Seed | 0 |
| Weitertrainiert von | - (frischer Start) |

## Reward-Gewichte

| Gewicht | Wert | Standard (v2.1) |
|---|---|---|
| `w_forward` | **2** | 3 |
| `v_target` | **1.18** | 1.3 |
| `w_overspeed` | **2** | 1 |
| `w_healthy` | **1** | 2.5 |
| `w_upright` | 1 | 1 |
| `upright_sigma` | 0.3 | 0.3 |
| `w_heading` | 0.5 | 0.5 |
| `w_angvel` | 0.005 | 0.005 |
| `w_ctrl` | 0.05 | 0.05 |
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
| `height_scan` | 0 | 0 |
| `friction_min` | **0.4** | 0 |
| `friction_max` | 1.2 | 1.2 |
| `push_force` | **80** | 0 |
| `push_every` | 3 | 3 |
| `level_mix` | 0 | 0 |
| `curr_safe` | 0 | 0 |
| `drill_mix` | 0 | 0 |
| `w_clearance` | 0 | 0 |
| `clearance_target` | 0.08 | 0.08 |
| `gait_ref` | **1** | 0 |
| `gait_cycle` | 1 | 1 |
| `action_scale` | 0.4 | 0.4 |
| `w_pose` | **3** | 0 |
| `w_jvel` | **0.5** | 0 |
| `w_phase` | **1** | 0 |
| `rsi` | **0.7** | 0 |

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

best_model (10,7 Mio.): menschlicher Gang, 0 Stürze in 60 Versuchen. final_model schlechter (8). Video: videos/mensch_best.mp4. Vergleich: EXPERIMENTE.md, „Menschlicher Gang“.
