"""
Alle laufenden Bots in anderen Szenen testen – trainiert NICHTS, liest nur die gespeicherten Modelle.

Läuft problemlos in einer zweiten Session neben den Trainings (train.py schreibt latest_model.zip
atomar, hier wird nur gelesen). Pro Bot und Szene: mehrere Versuche, deterministische Policy.

    python test_bots.py                                  # alle Bots in runs/, alle Szenen, aktueller Stand
    python test_bots.py --scenes parcours stairs         # nur bestimmte Szenen
    python test_bots.py runs/sac_v3e runs/sac_v3b        # nur bestimmte Bots
    python test_bots.py --model best                     # best_model statt latest_model
    python test_bots.py --video                          # pro Bot und Szene ein Video (1. Versuch)
    python test_bots.py --every 30                       # alle 30 min wiederholen (neuer Trainingsstand)
    python test_bots.py --scenes terrain --level 0.8     # Zufallsgelände, Schwierigkeit 0..1 (Standard 0.5)

Ergebnisse (Tabelle + Videos): tests/<datum_zeit>/  (nicht versioniert)
Live zuschauen:  mjpython watch.py runs/<bot> --scene parcours --seconds 45

Hinweis: Die Bots sind "blind" – sie spüren nur ihren Körper (Gelenke, Höhe über Boden), sehen das
Gelände aber nicht. Hindernisse meistern sie nur, wenn ihr Gang robust genug ist.
"""

import argparse
import glob
import json
import os
import time
from datetime import datetime

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from robowalker_env import RoboWalkerEnv, make_env, reward_from_run
from scenes import PARCOURS_SECTIONS, SCENES

HERE = os.path.dirname(os.path.abspath(__file__))


def load(run_dir, which):
    algo = json.load(open(os.path.join(run_dir, "config.json")))["algo"]
    cls = SAC if algo == "sac" else PPO
    model_path = os.path.join(run_dir, f"{which}_model.zip")
    for attempt in range(3):  # falls die Datei gerade ersetzt wird
        try:
            model = cls.load(model_path, device="cpu")
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    vn_path = os.path.join(run_dir, f"{which}_vecnormalize.pkl")
    vecnorm = None
    if os.path.exists(vn_path):
        vecnorm = VecNormalize.load(vn_path, DummyVecEnv([make_env]))
        vecnorm.training, vecnorm.norm_reward = False, False
    return model, vecnorm


def section(x):
    name = PARCOURS_SECTIONS[0][1]
    for start, n in PARCOURS_SECTIONS:
        if x >= start:
            name = n
    return name


def run(env, model, vecnorm, seed, frames):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    steps, max_x = 0, 0.0
    while True:
        o = vecnorm.normalize_obs(obs) if vecnorm is not None else obs
        action, _ = model.predict(o, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        steps += 1
        max_x = max(max_x, info["x_position"])
        if frames is not None:
            frames.append(env.render())
        if term or trunc:
            return dict(seconds=steps * base.dt, x=info["x_position"], max_x=max_x, fell=bool(term))


def test_once(runs, scenes, which, episodes, seconds, video, level=0.5):
    out_dir = os.path.join(HERE, "tests", datetime.now().strftime("%Y-%m-%d_%H%M"))
    os.makedirs(out_dir, exist_ok=True)
    lines = [f"# Test {datetime.now():%d.%m.%Y %H:%M}", "",
             f"Modell: `{which}`, {episodes} Versuche pro Szene, max. {seconds:g} s, deterministisch, Seeds 0–{episodes - 1}"
             + (f", Zufallsgelände Schwierigkeit {level:g}" if "terrain" in scenes else "") + ".", ""]
    header = "| Bot | Stand | Szene | ohne Sturz | Ø Distanz | Ø Tempo | Weitester Versuch | Parcours: erreicht |"
    lines += [header, "|---|---|---|---|---|---|---|---|"]
    print(header)
    for run_dir in runs:
        name = os.path.basename(os.path.normpath(run_dir))
        model, vecnorm = load(run_dir, which)
        stand = f"{model.num_timesteps / 1e6:.1f} Mio."
        weights = reward_from_run(run_dir)
        for scene in scenes:
            extra = {"terrain_level": level} if scene == "terrain" else {}
            base = RoboWalkerEnv(scene=scene, render_mode="rgb_array" if video else None, **weights, **extra)
            env = gym.wrappers.TimeLimit(base, max_episode_steps=int(round(seconds / base.dt)))
            res = []
            for ep in range(episodes):
                frames = [] if (video and ep == 0) else None
                res.append(run(env, model, vecnorm, ep, frames))
                if frames:
                    import imageio
                    imageio.mimsave(os.path.join(out_dir, f"{name}_{scene}.mp4"), frames,
                                    fps=base.metadata["render_fps"], macro_block_size=8)
            env.close()
            ok = np.mean([not r["fell"] for r in res]) * 100
            dist = np.mean([r["x"] for r in res])
            speed = sum(r["x"] for r in res) / sum(r["seconds"] for r in res)
            far = max(r["max_x"] for r in res)
            reached = ""
            if scene == "parcours":
                goal = PARCOURS_SECTIONS[-1][0]
                n_goal = sum(r["max_x"] >= goal for r in res)
                reached = f"{section(np.median([r['max_x'] for r in res]))} (Median), Ziel {n_goal}/{episodes}"
            row = (f"| `{name}` | {stand} | {scene} | {ok:.0f} % | {dist:.1f} m | {speed:.2f} m/s "
                   f"| {far:.1f} m | {reached} |")
            print(row, flush=True)
            lines.append(row)
    with open(os.path.join(out_dir, "ergebnis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nGespeichert: {out_dir}/ergebnis.md" + ("  (+ Videos)" if video else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="Lauf-Ordner (Standard: alle in runs/ mit Modell)")
    p.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    p.add_argument("--model", choices=["latest", "best"], default="latest")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seconds", type=float, default=30.0, help="max. Dauer pro Versuch (Parcours: ca. 30–45 s)")
    p.add_argument("--video", action="store_true", help="pro Bot und Szene ein Video vom 1. Versuch")
    p.add_argument("--every", type=float, default=0, help="alle N Minuten wiederholen (0 = einmal)")
    p.add_argument("--level", type=float, default=0.5, help="Szene terrain: Schwierigkeit 0..1")
    args = p.parse_args()

    while True:
        runs = args.runs or sorted(d for d in glob.glob(os.path.join(HERE, "runs", "*"))
                                   if os.path.exists(os.path.join(d, f"{args.model}_model.zip")))
        if not runs:
            p.error("Keine Bots gefunden.")
        test_once(runs, args.scenes, args.model, args.episodes, args.seconds, args.video, args.level)
        if not args.every:
            break
        print(f"Nächster Test in {args.every:g} min (Abbruch: Ctrl+C) ...")
        time.sleep(args.every * 60)


if __name__ == "__main__":
    main()
