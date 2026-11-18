"""
Live zuschauen, während trainiert wird – ohne das Training zu bremsen.

Terminal 1:   python train.py --name sac_v1
Terminal 2:   mjpython watch.py runs/sac_v1          (macOS: mjpython, sonst python)

Das Fenster spielt in Echtzeit immer wieder einen Versuch mit dem AKTUELLEN Trainingsstand ab.
Sobald train.py einen neueren Stand speichert (alle 20'000 Schritte), wird er automatisch geladen –
so sieht man ihn Schritt für Schritt besser laufen.

    mjpython watch.py runs/sac_v1 --model best     # nur das beste Modell anschauen
    mjpython watch.py --random                     # Zufallsbewegungen (vor dem Training)
    mjpython watch.py runs/sac_v1 --scene stairs   # flach trainiertes Modell auf der Treppe testen
    mjpython watch.py runs/sac_v1 --scene parcours --seconds 45   # Hindernis-Parcours (braucht mehr Zeit)
    mjpython watch.py runs/sac_v1 --scene terrain --level 0.7     # Zufallsgelände, jeder Versuch neu
"""

import argparse
import json
import os
import time

import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from live_view import LiveViewer
from robowalker_env import RoboWalkerEnv, make_env, reward_from_run
from scenes import SCENES


def run_scene(run_dir, scene):
    """Szene: --scene, sonst die des Trainingslaufs (config.json), sonst flat."""
    if scene:
        return scene
    cfg = os.path.join(run_dir or "", "config.json")
    return json.load(open(cfg)).get("scene", "flat") if run_dir and os.path.exists(cfg) else "flat"


def load(run_dir, which):
    algo = json.load(open(os.path.join(run_dir, "config.json")))["algo"]
    cls = SAC if algo == "sac" else PPO
    model_path = os.path.join(run_dir, f"{which}_model.zip")
    vn_path = os.path.join(run_dir, f"{which}_vecnormalize.pkl")
    model = cls.load(model_path, device="cpu")
    vecnorm = None
    if os.path.exists(vn_path):
        vecnorm = VecNormalize.load(vn_path, DummyVecEnv([make_env]))
        vecnorm.training = False
    return model, vecnorm, os.path.getmtime(model_path)


def wait_for(path):
    shown = False
    while not os.path.exists(path):
        if not shown:
            print(f"Warte auf {path} (train.py speichert den ersten Stand nach 20'000 Schritten) ...")
            shown = True
        time.sleep(5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?")
    p.add_argument("--model", choices=["latest", "best"], default="latest")
    p.add_argument("--random", action="store_true")
    p.add_argument("--speed", type=float, default=1.0, help="1 = Echtzeit, 2 = doppelt so schnell")
    p.add_argument("--scene", choices=SCENES, default=None, help="Gelände (Standard: das des Trainingslaufs)")
    p.add_argument("--seconds", type=float, default=20.0, help="max. Dauer eines Versuchs (Training: 20 s)")
    p.add_argument("--level", type=float, default=0.5, help="Szene terrain: Schwierigkeit 0..1 (jeder Versuch neues Gelände)")
    args = p.parse_args()
    if not args.random and not args.run:
        p.error("Bitte Lauf-Ordner angeben (z.B. runs/sac_v1) oder --random")

    scene = run_scene(args.run, args.scene)
    print(f"Szene: {scene}")
    base = RoboWalkerEnv(scene=scene, **reward_from_run(args.run), **({"terrain_level": args.level} if scene == "terrain" else {}))
    env = gym.wrappers.TimeLimit(base, max_episode_steps=int(round(args.seconds / base.dt)))
    viewer = LiveViewer(base.model, base.data)

    model = vecnorm = None
    mtime = 0.0
    model_path = None if args.random else os.path.join(args.run, f"{args.model}_model.zip")
    attempt, best = 0, 0.0

    while viewer.running:
        if model_path:
            wait_for(model_path)
            if os.path.getmtime(model_path) > mtime:
                time.sleep(1)  # Datei fertig schreiben lassen
                model, vecnorm, mtime = load(args.run, args.model)
                print(f"Neuer Stand geladen: {model.num_timesteps:,} Trainingsschritte".replace(",", "'"))

        obs, _ = env.reset(seed=attempt)
        viewer.update_terrain(base)
        attempt += 1
        stand = "Zufall" if model is None else f"{model.num_timesteps:,}".replace(",", "'")
        while viewer.running:
            if model is None:
                action = env.action_space.sample()
            else:
                o = vecnorm.normalize_obs(obs) if vecnorm is not None else obs
                action, _ = model.predict(o, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            dist = info["x_position"]
            viewer.show(
                ["Trainingsstand", "Versuch", "auf den Beinen", "Distanz", "Bestwert"],
                [stand, str(attempt), f"{base.data.time:.1f} s", f"{dist:+.2f} m", f"{max(best, dist):+.2f} m"],
                realtime_dt=base.dt / args.speed,
            )
            if term or trunc:
                best = max(best, dist)
                time.sleep(0.8)  # kurz stehen lassen, dann neuer Versuch
                break
    viewer.close()


if __name__ == "__main__":
    main()
