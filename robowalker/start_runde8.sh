#!/bin/bash
# Runde 8: ab sac_v7b best (0,33 Mio., Allrounder 61) mit Hindernis-Übung (drill_mix): Treppen und Balken in
# Testhöhe, damit Treppe (8 cm) und Parcours (6 cm, Balken bis 10 cm) nicht mehr die grossen Lücken bleiben.
# Replay-Buffer von sac_v4a (passt zu v7b best, wie bei Runde 7; Learning 12). Schutz mit Notbremse (Standard).
# Endet von selbst nach 1,5 Mio. Schritten (Bestwerte entstanden bisher nur in der ersten Million).
# Start (im Ordner robowalker), je Lauf ein Terminal:  ./start_runde8.sh sac_v8a
# Braucht runs/sac_v4a/replay_buffer.npz (1,3 GB, nicht in Git; liegt auf dem Mac).
set -e
cd "$(dirname "$0")"
base="w_forward=5,w_upright=2,height_scan=1,level_mix=0.3,curr_safe=1,friction_min=0.25,push_force=80"
case "$1" in
  sac_v8a) extra=",drill_mix=0.3"; note="Runde 8: ab v7b best + Hindernis-Übung 30 %" ;;
  sac_v8b) extra=",drill_mix=0.5"; note="Runde 8: ab v7b best + Hindernis-Übung 50 %" ;;
  *) echo "Aufruf: ./start_runde8.sh sac_v8a|sac_v8b"; exit 1 ;;
esac
if [ -f "runs/$1/config.json" ]; then
  exec caffeinate -i ../.venv/bin/python train.py --resume "runs/$1" --steps 1500000
fi
exec caffeinate -i ../.venv/bin/python train.py --name "$1" --scene terrain \
  --init-from runs/sac_v7b/best_model.zip --init-buffer runs/sac_v4a/replay_buffer.npz --eval-mix --steps 1500000 \
  --reward "$base$extra" --note "$note"
