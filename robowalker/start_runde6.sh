#!/bin/bash
# Runde 6 = Runde 5 nochmals, diesmal MIT dem Replay-Buffer von sac_v4a (Learning 10).
# Start (im Ordner robowalker), je Lauf ein Terminal:  ./start_runde6.sh sac_v6a
# Braucht runs/sac_v4a/replay_buffer.npz (1,3 GB, nicht in Git; liegt auf dem Mac).
set -e
cd "$(dirname "$0")"
base="w_forward=5,w_upright=2,height_scan=1"
case "$1" in
  sac_v6o) extra="";                                   note="Runde 6 Kontrolle: ab v4a mit dessen Replay-Buffer" ;;
  sac_v6a) extra=",friction_min=0.25,push_force=80";   note="Runde 6: wie v5a (Reibung 0,25-1,2 + Stösse 80 N), mit v4a-Buffer" ;;
  sac_v6b) extra=",level_mix=0.3,curr_safe=1";         note="Runde 6: wie v5b (gemischte Schwierigkeit + sicheres Ankommen), mit v4a-Buffer" ;;
  sac_v6c) extra=",w_clearance=1.5";                   note="Runde 6: wie v5c (Fussfreiheit 8 cm), mit v4a-Buffer (alte Rewards ohne Fussfreiheit)" ;;
  *) echo "Aufruf: ./start_runde6.sh sac_v6o|sac_v6a|sac_v6b|sac_v6c"; exit 1 ;;
esac
if [ -f "runs/$1/config.json" ]; then
  exec caffeinate -i ../.venv/bin/python train.py --resume "runs/$1" --steps 1000000000
fi
exec caffeinate -i ../.venv/bin/python train.py --name "$1" --scene terrain \
  --init-from runs/sac_v4a/final_model.zip --init-buffer --eval-mix --steps 1000000000 \
  --reward "$base$extra" --note "$note"
