"""
Allrounder-Test: Wie gut kommt ein Bot über ALLE Geländearten? Trainiert nichts, liest nur Modelle.

Pro Bot und Prüfung mehrere Versuche à 30 s (deterministisch, Seeds 0..n-1). Note pro Prüfung =
Ø min(Distanz / Zieldistanz, 1), Zieldistanz 20 m (Parcours: bis zum Ziel-Plateau). Gesamtnote =
Mittel aller Prüfungen x 100. 100 = kommt überall weit genug, ohne vorher zu stürzen.

    python allround.py                           # alle Bots in runs/, latest_model
    python allround.py runs/sac_v4a runs/sac_v5a --model best
    python allround.py --episodes 10             # genauer (dauert länger)

Prüfungen: flach, Steine, Rampe, Treppe, Eis, Parcours, Zufallsgelände 0,3 / 0,6, Zufallsgelände 0,3 auf
rutschigem Boden (Reibung 0,4), flach mit Stössen (80 N). Ergebnis zusätzlich in tests/<datum>/allround.md.
"""

import argparse
import glob
import os
from datetime import datetime

import gymnasium as gym
import numpy as np

from robowalker_env import RoboWalkerEnv, reward_from_run
from scenes import PARCOURS_SECTIONS
from test_bots import HERE, load, run

GOAL = 20.0
# (Name, Szene, Zusatz-Einstellungen)
CHECKS = [
    ("flach", "flat", {}),
    ("Steine", "rough", {}),
    ("Rampe", "slope", {}),
    ("Treppe", "stairs", {}),
    ("Eis", "ice", {}),
    ("Parcours", "parcours", {}),
    ("Gelände 0,3", "terrain", {"terrain_level": 0.3}),
    ("Gelände 0,6", "terrain", {"terrain_level": 0.6}),
    ("Gelände 0,3 rutschig", "terrain", {"terrain_level": 0.3, "friction_cycle": (0.4,)}),
    ("Stösse", "flat", {"push_force": 80.0, "push_every": 2.0}),
]
# Trainings-Zufall der Runde 5 in den Tests ausschalten (feste Bedingungen für alle Bots)
NEUTRAL = {"friction_min": 0.0, "push_force": 0.0, "level_mix": 0.0, "drill_mix": 0.0, "stair_mix": 0.0}


def check(run_dir, model, vecnorm, scene, extra, episodes, seconds):
    weights = {**reward_from_run(run_dir), **NEUTRAL, **extra}
    base = RoboWalkerEnv(scene=scene, **weights)
    env = gym.wrappers.TimeLimit(base, max_episode_steps=int(round(seconds / base.dt)))
    goal = PARCOURS_SECTIONS[-1][0] if scene == "parcours" else GOAL
    res = [run(env, model, vecnorm, ep, None) for ep in range(episodes)]
    env.close()
    score = np.mean([min(max(r["max_x"], 0.0) / goal, 1.0) for r in res])
    no_fall = np.mean([not r["fell"] for r in res])
    return score, no_fall


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="Lauf-Ordner (Standard: alle in runs/ mit Modell)")
    p.add_argument("--model", choices=["latest", "best"], default="latest")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seconds", type=float, default=30.0)
    args = p.parse_args()
    runs = args.runs or sorted(d for d in glob.glob(os.path.join(HERE, "runs", "*"))
                               if os.path.exists(os.path.join(d, f"{args.model}_model.zip")))

    header = "| Bot | Stand | " + " | ".join(n for n, _, _ in CHECKS) + " | **Gesamt** |"
    lines = [f"# Allrounder-Test {datetime.now():%d.%m.%Y %H:%M}", "",
             f"Modell `{args.model}`, {args.episodes} Versuche à {args.seconds:g} s pro Prüfung, deterministisch. "
             f"Zelle = Note (0–100, Distanz bis {GOAL:g} m bzw. Parcours-Ziel) / Anteil ohne Sturz.", "",
             header, "|---|---|" + "---|" * (len(CHECKS) + 1)]
    print(header, flush=True)
    for run_dir in runs:
        name = os.path.basename(os.path.normpath(run_dir))
        model, vecnorm = load(run_dir, args.model)
        cells, scores = [], []
        for _, scene, extra in CHECKS:
            score, no_fall = check(run_dir, model, vecnorm, scene, extra, args.episodes, args.seconds)
            scores.append(score)
            cells.append(f"{score * 100:.0f} / {no_fall * 100:.0f} %")
        row = (f"| `{name}` | {model.num_timesteps / 1e6:.1f} Mio. | " + " | ".join(cells)
               + f" | **{np.mean(scores) * 100:.0f}** |")
        print(row, flush=True)
        lines.append(row)
    out_dir = os.path.join(HERE, "tests", datetime.now().strftime("%Y-%m-%d_%H%M"))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "allround.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nGespeichert: {out_dir}/allround.md")


if __name__ == "__main__":
    main()
