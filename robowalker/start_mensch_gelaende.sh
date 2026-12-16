#!/bin/bash
# Menschlicher Gang auf schwierigem Gelände (Steine, Treppen, Eis): ab ppo_mensch_d, mehr Treppen/Balken (drill_mix),
# rutschiger Boden, Stösse; e/f/h mit Vorlage, die die Füsse passend zum Gelände hebt (gait_lift).
# Start (im Ordner robowalker):  ./start_mensch_gelaende.sh ppo_mensch_e..r [Schritte]   (nochmals = fortsetzen)
set -e
cd "$(dirname "$0")"
steps="${2:-20000000}"
base="gait_ref=1,v_target=1.18,w_forward=2,w_overspeed=2,w_healthy=1,w_arm=0,w_air=0,w_smooth=0.05,w_lateral=0.5,rsi=0.5"
base="$base,height_scan=1,action_scale=0.6,w_jvel=0.25,w_phase=0.5,level_mix=0.6,curr_safe=1,drill_mix=0.5,friction_min=0.2,push_force=80"
from=ppo_mensch_d; lr=2e-4; std=0.3; r2="follow_line=1,drill_mix=0.7"; r3="follow_line=1,drill_mix=0.4"
case "$1" in
  ppo_mensch_e|_smoke) extra="gait_lift=1,w_pose=2"; note="Mensch Gelände: Vorlage hebt Füsse" ;;
  ppo_mensch_f) extra="gait_lift=1,w_pose=1,w_clearance=0.5"; note="Mensch Gelände: Vorlage hebt Füsse, lockerer, Fussfreiheit" ;;
  ppo_mensch_g) extra="w_pose=1,w_clearance=1"; note="Mensch Gelände, Kontrolle: feste Vorlage, nur Fussfreiheit" ;;
  ppo_mensch_h) extra="gait_lift=1,w_pose=2,gait_cycle=1.15,v_target=1.0"; note="Mensch Gelände: wie e, langsamerer Schritt (1,15 s, 1,0 m/s)" ;;
  # Runde 2: Spur halten (follow_line), 70 % Hindernis-Übungen, ab den Ständen von e/f/g
  ppo_mensch_i) from=ppo_mensch_e; extra="$r2,gait_lift=1,w_pose=2"; note="Mensch Gelände 2: ab e, Spurhaltung, mehr Treppen" ;;
  ppo_mensch_j) from=ppo_mensch_f; extra="$r2,gait_lift=1,w_pose=1,w_clearance=0.5"; note="Mensch Gelände 2: ab f, Spurhaltung, mehr Treppen" ;;
  ppo_mensch_k) from=ppo_mensch_g; extra="$r2,w_pose=1,w_clearance=1"; note="Mensch Gelände 2, Kontrolle: ab g, feste Vorlage, Spurhaltung" ;;
  ppo_mensch_l) from=ppo_mensch_f; extra="$r2,gait_lift=1,w_pose=1,w_clearance=0.5,v_target=0.9,w_forward=3"; note="Mensch Gelände 2: wie j, Zieltempo 0,9 m/s (kürzere Schritte)" ;;
  # Runde 3: lange Treppen (stair_mix), ab j/k
  ppo_mensch_m) from=ppo_mensch_j; extra="$r3,stair_mix=0.5,gait_lift=1,w_pose=1,w_clearance=0.5"; note="Mensch Gelände 3: ab j, 50 % lange Treppen" ;;
  ppo_mensch_n) from=ppo_mensch_j; extra="$r3,stair_mix=0.7,gait_lift=1,w_pose=1,w_clearance=0.5"; note="Mensch Gelände 3: ab j, 70 % lange Treppen" ;;
  ppo_mensch_o) from=ppo_mensch_k; extra="$r3,stair_mix=0.5,w_pose=1,w_clearance=1"; note="Mensch Gelände 3, Kontrolle: ab k, feste Vorlage, 50 % lange Treppen" ;;
  ppo_mensch_p) from=ppo_mensch_j; extra="$r3,stair_mix=0.5,gait_lift=1,w_pose=1,w_clearance=0.5,w_ctrl=0.02,w_upright=0.5"; note="Mensch Gelände 3: wie m, darf mehr Kraft brauchen und sich mehr vorlehnen" ;;
  # Runde 4: Feinschliff ab dem besten Stand von n (6,8 Mio.), kleine Lernrate, weniger Erkundung
  ppo_mensch_q) from=ppo_mensch_n/checkpoints/model_6800000_steps.zip; lr=5e-5; std=0.2; extra="$r3,stair_mix=0.6,gait_lift=1,w_pose=1,w_clearance=0.5"; note="Mensch Gelände 4: Feinschliff ab n 6,8 Mio." ;;
  ppo_mensch_r) from=ppo_mensch_n/checkpoints/model_6800000_steps.zip; lr=5e-5; std=0.2; extra="$r3,stair_mix=0.6,gait_lift=1,w_pose=2,w_clearance=0.5"; note="Mensch Gelände 4: Feinschliff ab n 6,8 Mio., näher an der Vorlage" ;;
  *) echo "Aufruf: ./start_mensch_gelaende.sh ppo_mensch_e..r [Schritte]"; exit 1 ;;
esac
if [ -f "runs/$1/config.json" ]; then
  exec caffeinate -i ../.venv/bin/python train.py --resume "runs/$1" --steps "$steps"
fi
exec caffeinate -i ../.venv/bin/python train.py --name "$1" --scene terrain --init-from runs/$from --steps "$steps" \
  --n-envs 16 --one-process --finetune-lr $lr --ppo-std $std --eval-every 200000 --eval-mix --no-video \
  --reward "$base,$extra" --note "$note"
