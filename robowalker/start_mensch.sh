#!/bin/bash
# Menschlicher Gang: Imitation einer Referenzbewegung (gangreferenz.py) mit PPO, 16 Umgebungen in einem Prozess.
# Start (im Ordner robowalker), je Lauf ein Terminal:  ./start_mensch.sh ppo_mensch_a [Schritte]
# Nochmals aufrufen = fortsetzen (Schritte kommen dazu).
set -e
cd "$(dirname "$0")"
steps="${2:-15000000}"
base="gait_ref=1,v_target=1.18,w_forward=2,w_overspeed=2,w_healthy=1,w_arm=0,w_air=0,w_smooth=0.05,w_lateral=0.5,rsi=0.7"
scene=flat; more=""
case "$1" in
  ppo_mensch_a|_smoke) extra="w_pose=3,w_jvel=0.5,w_phase=1"; note="Mensch: nahe an der Referenz" ;;
  ppo_mensch_b) extra="w_pose=1.5,w_jvel=0.25,w_phase=0.5,w_ctrl=0.1,action_scale=0.5"; note="Mensch: lockere Referenz, mehr Gewicht auf wenig Kraft" ;;
  ppo_mensch_c) extra="w_pose=3,w_jvel=0.5,w_phase=1,friction_min=0.4,push_force=80"; note="Mensch: wie a + Reibung 0,4-1,2 und Stösse 80 N" ;;
  ppo_mensch_d) extra="w_pose=2,w_jvel=0.25,w_phase=0.5,action_scale=0.6,height_scan=1,level_mix=0.3,curr_safe=1"
                scene=terrain; more="--eval-mix"; note="Mensch: auf Zufallsgelände mit Höhenkarte und Lehrplan" ;;
  *) echo "Aufruf: ./start_mensch.sh ppo_mensch_a|b|c|d [Schritte]"; exit 1 ;;
esac
if [ -f "runs/$1/config.json" ]; then
  exec caffeinate -i ../.venv/bin/python train.py --resume "runs/$1" --steps "$steps"
fi
exec caffeinate -i ../.venv/bin/python train.py --algo ppo --name "$1" --scene $scene --steps "$steps" \
  --n-envs 16 --one-process --ppo-steps 512 --ppo-target-kl 0.03 --eval-every 100000 --video-every 1000000 $more \
  --reward "$base,$extra" --note "$note"
