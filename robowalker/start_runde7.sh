#!/bin/bash
# Runde 7: ab sac_v6b best (0,35 Mio.) mit dem Replay-Buffer von sac_v4a und Schutz gegen Q-Divergenz (Standard).
# (Der Buffer von v6b ist von 6,8 Mio. und passt nicht zu best_model: Fehlstart 09.12.)
# Start (im Ordner robowalker), je Lauf ein Terminal:  ./start_runde7.sh sac_v7a
# Braucht runs/sac_v4a/replay_buffer.npz (1,3 GB, nicht in Git; liegt auf dem Mac).
set -e
cd "$(dirname "$0")"
base="w_forward=5,w_upright=2,height_scan=1,level_mix=0.3,curr_safe=1"
case "$1" in
  sac_v7a) extra="";                                 note="Runde 7: ab v6b best, gleiche Einstellungen, mit Schutz gegen Q-Divergenz" ;;
  sac_v7b) extra=",friction_min=0.25,push_force=80"; note="Runde 7: ab v6b best + Reibung 0,25-1,2 und Stösse 80 N, mit Schutz" ;;
  *) echo "Aufruf: ./start_runde7.sh sac_v7a|sac_v7b"; exit 1 ;;
esac
if [ -f "runs/$1/config.json" ]; then
  exec caffeinate -i ../.venv/bin/python train.py --resume "runs/$1" --steps 1000000000
fi
exec caffeinate -i ../.venv/bin/python train.py --name "$1" --scene terrain \
  --init-from runs/sac_v6b/best_model.zip --init-buffer runs/sac_v4a/replay_buffer.npz --eval-mix --steps 1000000000 \
  --reward "$base$extra" --note "$note"
