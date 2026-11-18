"""
Trainierte Policy testen und die Bewegung für Blender exportieren.

Beispiele
    python evaluate.py runs/sac_20260921_150000                 # bestes Modell, 1 Episode
    python evaluate.py runs/<lauf> --episodes 5                 # Statistik über 5 Episoden
    python evaluate.py runs/<lauf> --video walk.mp4             # Video aus MuJoCo rendern
    python evaluate.py runs/<lauf> --model final                # final_model statt best_model
    python evaluate.py runs/<lauf> --checkpoint 400000          # einen Zwischenstand ansehen
    python evaluate.py --random                                 # Zufalls-Policy (Vergleich im Bericht)
    python evaluate.py runs/<lauf> --scene stairs --episodes 5  # in anderer Szene testen (Übertragbarkeit)

Ausgabe: rollout.npz im Lauf-Ordner (bzw. --out) mit den Posen aller Bodies pro Frame.
Diese Datei liest play_in_blender.py ein.
"""

import argparse
import json
import os

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from robowalker_env import RoboWalkerEnv, make_env, reward_from_run
from scenes import SCENES


def run_scene(run_dir, scene):
    """Szene: --scene, sonst die des Trainingslaufs (config.json), sonst flat."""
    if scene:
        return scene
    cfg = os.path.join(run_dir or "", "config.json")
    return json.load(open(cfg)).get("scene", "flat") if run_dir and os.path.exists(cfg) else "flat"


def load_policy(run_dir, which, checkpoint):
    import json
    algo = json.load(open(os.path.join(run_dir, "config.json")))["algo"]
    cls = SAC if algo == "sac" else PPO
    if checkpoint:
        model_path = os.path.join(run_dir, "checkpoints", f"model_{checkpoint}_steps.zip")
        vn_path = os.path.join(run_dir, "checkpoints", f"model_vecnormalize_{checkpoint}_steps.pkl")
    elif which == "best":
        model_path = os.path.join(run_dir, "best_model.zip")
        vn_path = os.path.join(run_dir, "best_vecnormalize.pkl")
    else:
        model_path = os.path.join(run_dir, "final_model.zip")
        vn_path = os.path.join(run_dir, "vecnormalize.pkl")
    model = cls.load(model_path, device="cpu")
    vecnorm = None
    if os.path.exists(vn_path):
        vecnorm = VecNormalize.load(vn_path, DummyVecEnv([make_env]))
        vecnorm.training = False
        vecnorm.norm_reward = False
    print(f"Modell: {model_path}" + (f"  (+ {os.path.basename(vn_path)})" if vecnorm else ""))
    return model, vecnorm


def run_episode(env, policy, vecnorm, seed, record, frames):
    obs, _ = env.reset(seed=seed)
    total, steps = 0.0, 0
    poses_pos, poses_quat, qpos = [], [], []
    while True:
        if policy is None:
            action = env.action_space.sample()
        else:
            o = vecnorm.normalize_obs(obs) if vecnorm is not None else obs
            action, _ = policy.predict(o, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        total += r
        steps += 1
        if record:
            poses_pos.append(env.unwrapped.data.xpos.copy())
            poses_quat.append(env.unwrapped.data.xquat.copy())
            qpos.append(env.unwrapped.data.qpos.copy())
        if frames is not None:
            frames.append(env.render())
        if term or trunc:
            break
    return total, steps, info["x_position"], (poses_pos, poses_quat, qpos)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", help="Ordner des Trainingslaufs (runs/<name>)")
    p.add_argument("--model", choices=["best", "final"], default="best")
    p.add_argument("--checkpoint", type=int, default=None, help="z.B. 400000 für model_400000_steps")
    p.add_argument("--random", action="store_true", help="Zufallsaktionen statt Policy")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", default=None, help="MP4-Datei (benötigt: pip install imageio[ffmpeg])")
    p.add_argument("--out", default=None, help="Pfad für rollout.npz")
    p.add_argument("--scene", choices=SCENES, default=None, help="Gelände (Standard: das des Trainingslaufs)")
    p.add_argument("--level", type=float, default=0.5, help="Szene terrain: Schwierigkeit 0..1")
    args = p.parse_args()

    if not args.random and not args.run:
        p.error("Bitte einen Lauf-Ordner angeben oder --random verwenden.")

    policy, vecnorm = (None, None) if args.random else load_policy(args.run, args.model, args.checkpoint)
    scene = run_scene(args.run, args.scene)
    print(f"Szene: {scene}")
    env = RoboWalkerEnv(scene=scene, **reward_from_run(args.run), render_mode="rgb_array" if args.video else None,
                        **({"terrain_level": args.level} if scene == "terrain" else {}))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=1000)
    base = env.unwrapped

    results = []
    best = None
    for ep in range(args.episodes):
        frames = [] if (args.video and ep == 0) else None
        total, steps, dist, rec = run_episode(env, policy, vecnorm, args.seed + ep, record=True, frames=frames)
        results.append((total, steps, dist))
        print(f"Episode {ep + 1}: Reward {total:8.1f} | {steps * base.dt:5.1f} s | Distanz {dist:6.2f} m "
              f"| Ø {dist / (steps * base.dt):.2f} m/s")
        if best is None or dist > best[0]:
            best = (dist, rec)
        if frames:
            import imageio
            imageio.mimsave(args.video, frames, fps=base.metadata["render_fps"])
            print("Video gespeichert:", args.video)

    if args.episodes > 1:
        r = np.array(results)
        print(f"Mittel: Reward {r[:, 0].mean():.1f} ± {r[:, 0].std():.1f} | "
              f"Dauer {r[:, 1].mean() * base.dt:.1f} s | Distanz {r[:, 2].mean():.2f} ± {r[:, 2].std():.2f} m")

    # weiteste Episode für Blender exportieren
    pos, quat, qpos = best[1]
    names = [base.model.body(i).name for i in range(base.model.nbody)]
    out = args.out or os.path.join(args.run or ".", "rollout.npz")
    np.savez_compressed(out, body_names=np.array(names), xpos=np.array(pos), xquat=np.array(quat),
                        qpos=np.array(qpos), fps=base.metadata["render_fps"])
    print(f"Rollout ({len(pos)} Frames) gespeichert: {out}  -> in Blender mit play_in_blender.py laden")


if __name__ == "__main__":
    main()
