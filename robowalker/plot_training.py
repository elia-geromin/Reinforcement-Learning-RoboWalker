"""
Lernkurven eines oder mehrerer Trainingsläufe zeichnen (für den Projektbericht).

    python plot_training.py runs/sac_xyz
    python plot_training.py runs/sac_xyz runs/ppo_abc --out vergleich.png

Liest die Monitor-CSVs (jede beendete Trainings-Episode) und zeigt, geglättet über die Zeit:
Episoden-Reward, Episodendauer (wie lange er nicht umfällt) und gelaufene Distanz.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_run(run_dir):
    frames = []
    for f in glob.glob(os.path.join(run_dir, "monitor", "*.monitor.csv")):
        frames.append(pd.read_csv(f, skiprows=1))
    if not frames:
        raise FileNotFoundError(f"Keine Monitor-Dateien in {run_dir}/monitor")
    df = pd.concat(frames).sort_values("t").reset_index(drop=True)
    df["timesteps"] = df["l"].cumsum()
    return df


def smooth(y, n):
    return pd.Series(y).rolling(n, min_periods=1).mean().to_numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--window", type=int, default=100, help="Glättung über N Episoden")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for run in args.runs:
        df = load_run(run)
        x = df["timesteps"] / 1e6
        label = os.path.basename(os.path.normpath(run))
        axes[0].plot(x, smooth(df["r"], args.window), label=label)
        axes[1].plot(x, smooth(df["l"] * 0.02, args.window), label=label)
        if "x_position" in df:
            axes[2].plot(x, smooth(df["x_position"], args.window), label=label)

    titles = ["Episoden-Reward", "Episodendauer [s] (max. 20 s)", "Gelaufene Distanz [m]"]
    for ax, t in zip(axes, titles):
        ax.set_title(t)
        ax.set_xlabel("Umgebungsschritte [Mio.]")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("RoboWalker – Lernkurven")
    fig.tight_layout()
    out = args.out or os.path.join(args.runs[0], "learning_curves.png")
    fig.savefig(out, dpi=150)
    print("Gespeichert:", out)


if __name__ == "__main__":
    main()
