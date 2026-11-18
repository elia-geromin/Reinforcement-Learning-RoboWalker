"""
Rennen: alle laufenden Bots gleichzeitig in EINEM Fenster, jeder auf seiner eigenen Bahn.

Trainiert nichts, liest nur die gespeicherten Modelle (läuft problemlos neben den Trainings).
Jeder Bot hat seine eigene Simulation, sie beeinflussen sich also nicht. Gezeichnet werden
alle in dieselbe Szene, eingefärbt pro Bot. Fällt einer, bleibt er liegen, bis die Runde zu
Ende ist; danach starten alle neu (mit dem neuesten Trainingsstand).

    mjpython race.py                                 # alle Bots in runs/, Parcours
    mjpython race.py --scene flat --seconds 20       # auf flachem Boden
    mjpython race.py runs/sac_v3e runs/sac_v3f       # nur bestimmte Bots
    mjpython race.py --model best                    # best_model statt latest_model
    mjpython race.py --scene terrain --level 0.6     # Zufallsgelände, jede Runde neu (für alle gleich)

Bedienung: Maus ziehen = Kamera drehen, Scrollen = Zoom. Die Kamera folgt dem Feld.
"""

import argparse
import glob
import os
import time

import gymnasium as gym
import mujoco
import numpy as np

from live_view import LiveViewer
from robowalker_env import RoboWalkerEnv, reward_from_run
from scenes import PARCOURS_SECTIONS, SCENES, TERRAIN_GROUP
from test_bots import load, section

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = [("rot", (0.9, 0.2, 0.2)), ("blau", (0.2, 0.45, 0.95)), ("grün", (0.2, 0.8, 0.3)),
          ("gelb", (0.95, 0.85, 0.2)), ("violett", (0.7, 0.3, 0.9)), ("türkis", (0.2, 0.85, 0.85))]


def tint(model, rgb):
    """Roboter-Geoms dieses Modells einfärben (nur diese Simulation, das Gelände bleibt)."""
    for g in range(model.ngeom):
        if model.geom_group[g] == TERRAIN_GROUP:
            continue
        mat = model.geom_matid[g]
        base = model.mat_rgba[mat][:3] if mat >= 0 else model.geom_rgba[g][:3]
        model.geom_rgba[g][:3] = 0.45 * base + 0.55 * np.array(rgb)
        model.geom_rgba[g][3] = 1.0
        model.geom_matid[g] = -1


class Bot:
    def __init__(self, run_dir, which, scene, seconds, lane_y, color, level=0.5):
        self.run_dir, self.which = run_dir, which
        self.name = os.path.basename(os.path.normpath(run_dir))
        self.color_name, rgb = color
        self.base = RoboWalkerEnv(scene=scene, **reward_from_run(run_dir),
                                  **({"terrain_level": level} if scene == "terrain" else {}))
        self.env = gym.wrappers.TimeLimit(self.base, max_episode_steps=int(round(seconds / self.base.dt)))
        tint(self.base.model, rgb)
        self.lane_y = lane_y
        self.model_path = os.path.join(run_dir, f"{which}_model.zip")
        self.mtime = 0.0
        self.policy = self.vecnorm = None
        self.reload()

    def reload(self):
        m = os.path.getmtime(self.model_path)
        if m > self.mtime:
            self.policy, self.vecnorm = load(self.run_dir, self.which)
            self.mtime = m

    def reset(self, seed):
        self.obs, _ = self.env.reset(seed=seed)
        d = self.base.data
        d.qpos[1] += self.lane_y          # eigene Bahn; die Beobachtung enthält x/y nicht
        mujoco.mj_forward(self.base.model, d)
        self.obs = self.base._obs()
        self.done, self.fell, self.x = False, False, 0.0

    def step(self):
        if self.done:
            return
        o = self.vecnorm.normalize_obs(self.obs) if self.vecnorm is not None else self.obs
        action, _ = self.policy.predict(o, deterministic=True)
        self.obs, _, term, trunc, info = self.env.step(action)
        self.x = info["x_position"]
        if term or trunc:
            self.done, self.fell = True, bool(term)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="Lauf-Ordner (Standard: alle in runs/ mit Modell)")
    p.add_argument("--scene", choices=SCENES, default="parcours")
    p.add_argument("--model", choices=["latest", "best"], default="latest")
    p.add_argument("--seconds", type=float, default=45.0, help="max. Dauer einer Runde")
    p.add_argument("--lane", type=float, default=1.0, help="Abstand der Bahnen in m")
    p.add_argument("--speed", type=float, default=1.0, help="1 = Echtzeit")
    p.add_argument("--level", type=float, default=0.5, help="Szene terrain: Schwierigkeit 0..1")
    args = p.parse_args()

    runs = args.runs or sorted(d for d in glob.glob(os.path.join(HERE, "runs", "*"))
                               if os.path.exists(os.path.join(d, f"{args.model}_model.zip")))
    if not runs:
        p.error("Keine Bots gefunden.")
    n = len(runs)
    bots = [Bot(r, args.model, args.scene, args.seconds, (i - (n - 1) / 2) * args.lane, COLORS[i % len(COLORS)], args.level)
            for i, r in enumerate(runs)]
    for b in bots:
        print(f"{b.color_name:8s} {b.name}  ({b.policy.num_timesteps / 1e6:.1f} Mio. Schritte, Bahn y = {b.lane_y:+.1f} m)")

    lead = bots[0]
    viewer = LiveViewer(lead.base.model, lead.base.data)
    h = viewer.handle
    with h.lock():
        h.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        h.cam.distance, h.cam.azimuth, h.cam.elevation = 6.0 + n, 70, -18
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    dt = lead.base.dt / args.speed

    rnd, wins = 0, {b.name: 0 for b in bots}
    while viewer.running:
        for b in bots:
            b.reload()
            b.reset(seed=rnd)  # gleicher Seed -> auf terrain für alle das gleiche Gelände
        viewer.update_terrain(lead.base)
        rnd += 1
        while viewer.running and not all(b.done for b in bots):
            for b in bots:
                b.step()
            with h.lock():
                scn = h.user_scn
                scn.ngeom = 0
                for b in bots[1:]:
                    mujoco.mjv_addGeoms(b.base.model, b.base.data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
                xs = [b.base.data.qpos[0] for b in bots]
                h.cam.lookat[:] = [np.mean(xs), 0.0, 0.8]
            left = [f"Runde {rnd}"] + [f"{b.color_name}: {b.name}" for b in bots]
            right = [f"{lead.base.data.time:.1f} s"] + [
                f"{b.x:5.1f} m" + (" gestürzt" if b.fell else (" fertig" if b.done else ""))
                + (f"  {section(b.x)}" if args.scene == "parcours" else "") for b in bots]
            viewer.show(left, right, realtime_dt=dt)
        if not viewer.running:
            break
        winner = max(bots, key=lambda b: b.x)
        wins[winner.name] += 1
        print(f"Runde {rnd}: " + ", ".join(f"{b.name} {b.x:.1f} m{' (gestürzt)' if b.fell else ''}" for b in bots)
              + f"  -> Sieger {winner.name} | Siege: " + ", ".join(f"{k} {v}" for k, v in wins.items()))
        t_end = time.time() + 2.0
        while viewer.running and time.time() < t_end:  # Endstand kurz zeigen
            viewer.show(left, right + [f"Sieger: {winner.name}"], realtime_dt=0.05)
    viewer.close()


if __name__ == "__main__":
    main()
