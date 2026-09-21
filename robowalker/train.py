"""
Training für RoboWalker mit Stable-Baselines3.

Beispiele
    python train.py                               # SAC, 2 Mio. Schritte (Empfehlung)
    python train.py --algo ppo --steps 20000000   # PPO mit mehreren parallelen Umgebungen
    python train.py --steps 50000 --name test     # kurzer Funktionstest
    python train.py --resume runs/sac_xyz         # Training fortsetzen

Während dem Training:  tensorboard --logdir runs
Ergebnisse pro Lauf in runs/<name>/:
    best_model.zip        bestes Modell laut Evaluation
    final_model.zip       Modell am Ende
    vecnormalize.pkl      Normalisierungs-Statistiken (nur PPO) zum final_model
    best_vecnormalize.pkl dito zum best_model (evaluate.py wählt automatisch die passende)
    monitor/*.csv         Episoden-Reward, -Länge und gelaufene Distanz (für plot_training.py)
    checkpoints/          Zwischenstände
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from robowalker_env import make_env

HERE = os.path.dirname(os.path.abspath(__file__))


class WalkStatsCallback(BaseCallback):
    """Schreibt Distanz und Geschwindigkeit pro Episode zusätzlich ins TensorBoard."""

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            ep = info.get("episode")
            if ep is not None:
                self.logger.record_mean("walk/distance_x", info.get("x_position", 0.0))
                self.logger.record_mean("walk/episode_seconds", ep["l"] * 0.02)
            if "x_velocity" in info:
                self.logger.record_mean("walk/x_velocity", info["x_velocity"])
        return True


class SaveVecNormalizeOnBest(BaseCallback):
    """Speichert die VecNormalize-Statistik passend zum besten Modell (nur PPO)."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self) -> bool:
        vn = self.model.get_vec_normalize_env()
        if vn is not None:
            vn.save(self.path)
        return True


def build_envs(algo, n_envs, run_dir, seed):
    monitor_dir = os.path.join(run_dir, "monitor")
    os.makedirs(monitor_dir, exist_ok=True)
    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    env = make_vec_env(
        make_env, n_envs=n_envs, seed=seed, vec_env_cls=vec_cls,
        monitor_dir=monitor_dir, monitor_kwargs={"info_keywords": ("x_position",)},
    )
    eval_env = make_vec_env(make_env, n_envs=1, seed=seed + 1000)
    if algo == "ppo":  # PPO profitiert stark von normalisierten Beobachtungen und Rewards
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    return env, eval_env


def build_model(algo, env, run_dir, seed, device):
    tb = os.path.join(run_dir, "tb")
    if algo == "sac":
        return SAC(
            "MlpPolicy", env,
            learning_rate=3e-4, buffer_size=1_000_000, batch_size=256,
            learning_starts=10_000, gamma=0.99, tau=0.005,
            train_freq=1, gradient_steps=1,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=tb, seed=seed, device=device, verbose=1,
        )
    return PPO(
        "MlpPolicy", env,
        learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
        vf_coef=0.5, max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                           activation_fn=torch.nn.ReLU, log_std_init=-1.0),
        tensorboard_log=tb, seed=seed, device=device, verbose=1,
    )


def main():
    p = argparse.ArgumentParser(description="RoboWalker mit RL trainieren")
    p.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    p.add_argument("--steps", type=int, default=2_000_000, help="Anzahl Umgebungsschritte")
    p.add_argument("--n-envs", type=int, default=None, help="parallele Umgebungen (Standard: SAC 1, PPO 8)")
    p.add_argument("--name", default=None, help="Name des Laufs (Ordner unter runs/)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", help="cpu ist für diese kleinen Netze meist am schnellsten")
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--resume", default=None, help="Pfad zu einem bestehenden runs/<name>-Ordner")
    args = p.parse_args()

    if args.resume:
        run_dir = os.path.abspath(args.resume)
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
        args.algo = cfg["algo"]
        args.n_envs = args.n_envs or cfg["n_envs"]
    else:
        name = args.name or f"{args.algo}_{time.strftime('%Y%m%d_%H%M%S')}"
        run_dir = os.path.join(HERE, "runs", name)
    n_envs = args.n_envs or (1 if args.algo == "sac" else 8)
    os.makedirs(run_dir, exist_ok=True)
    json.dump({**vars(args), "n_envs": n_envs}, open(os.path.join(run_dir, "config.json"), "w"), indent=2)

    env, eval_env = build_envs(args.algo, n_envs, run_dir, args.seed)
    algo_cls = SAC if args.algo == "sac" else PPO

    if args.resume:
        last = os.path.join(run_dir, "final_model.zip")
        if not os.path.exists(last):
            ckpts = sorted(os.listdir(os.path.join(run_dir, "checkpoints")))
            zips = [c for c in ckpts if c.endswith(".zip")]
            last = os.path.join(run_dir, "checkpoints", sorted(zips, key=lambda c: int(c.split("_")[-2]))[-1])
        vn = os.path.join(run_dir, "vecnormalize.pkl")
        if args.algo == "ppo" and os.path.exists(vn):
            env = VecNormalize.load(vn, env.venv)
        model = algo_cls.load(last, env=env, device=args.device)
        print("Fortsetzen ab", last)
    else:
        model = build_model(args.algo, env, run_dir, args.seed, args.device)

    eval_every = max(args.eval_every // n_envs, 1)
    callbacks = CallbackList([
        WalkStatsCallback(),
        CheckpointCallback(save_freq=max(200_000 // n_envs, 1), save_path=os.path.join(run_dir, "checkpoints"),
                           name_prefix="model", save_vecnormalize=True),
        EvalCallback(eval_env, n_eval_episodes=5, eval_freq=eval_every, deterministic=True,
                     best_model_save_path=run_dir, log_path=os.path.join(run_dir, "eval"),
                     callback_on_new_best=SaveVecNormalizeOnBest(os.path.join(run_dir, "best_vecnormalize.pkl"))),
    ])

    print(f"Training {args.algo.upper()} | {args.steps:,} Schritte | {n_envs} Umgebung(en) | Ordner: {run_dir}")
    t0 = time.time()
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks,
                    reset_num_timesteps=not args.resume, tb_log_name=args.algo)
    except KeyboardInterrupt:
        print("\nAbgebrochen – speichere aktuellen Stand ...")
    model.save(os.path.join(run_dir, "final_model"))
    if isinstance(env, VecNormalize):
        env.save(os.path.join(run_dir, "vecnormalize.pkl"))
    env.close()
    print(f"Fertig nach {(time.time() - t0) / 60:.1f} min. Ergebnisse: {run_dir}")


if __name__ == "__main__":
    main()
