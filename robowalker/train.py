"""
Training für RoboWalker mit Stable-Baselines3.

Beispiele
    python train.py                               # SAC, 2 Mio. Schritte (Empfehlung)
    python train.py --algo ppo --steps 20000000   # PPO mit mehreren parallelen Umgebungen
    python train.py --steps 50000 --name test     # kurzer Funktionstest
    python train.py --resume runs/sac_xyz         # Training fortsetzen
    python train.py --scene stairs --init-from runs/sac_v1 --name sac_stairs
                                                  # Gelerntes auf neue Szene übertragen (Feintuning)
    python train.py --name sac_v3a --reward w_arm=0.15,w_air=5
                                                  # Reward-Variante: nur diese Gewichte weichen ab

LIVE ZUSEHEN (Fenster mit der Figur, zeigt jede Trainings-Episode):
    mjpython train.py --live                      # macOS: mjpython statt python!
    mjpython train.py --live --live-speed 1       # in Echtzeit (bremst das Training stark)
    Fenster schliessen = Training läuft ohne Ansicht weiter.
    Alternative ohne Bremsen des Trainings: in einem 2. Terminal  mjpython watch.py runs/<name>

Während dem Training:  tensorboard --logdir runs
Ergebnisse pro Lauf in runs/<name>/:
    best_model.zip        bestes Modell laut Evaluation
    final_model.zip       Modell am Ende
    vecnormalize.pkl      Normalisierungs-Statistiken (nur PPO) zum final_model
    best_vecnormalize.pkl dito zum best_model (evaluate.py wählt automatisch die passende)
    monitor/*.csv         Episoden-Reward, -Länge und gelaufene Distanz (für plot_training.py)
    checkpoints/          Zwischenstände
    latest_model.zip      aktueller Stand (alle 20'000 Schritte), für watch.py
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

from robowalker_env import REWARD_DEFAULTS, RoboWalkerEnv, make_env, parse_reward, reward_table
from scenes import SCENES

HERE = os.path.dirname(os.path.abspath(__file__))


class WalkStatsCallback(BaseCallback):
    """Schreibt Distanz und Geschwindigkeit pro Episode zusätzlich ins TensorBoard."""

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            ep = info.get("episode")
            if ep is not None:
                self.logger.record_mean("walk/distance_x", info.get("x_position", 0.0))
                self.logger.record_mean("walk/episode_seconds", ep["l"] * 0.02)
                if "terrain_level" in info:  # Szene terrain: Stand des Lehrplans
                    self.logger.record_mean("terrain/level", info["terrain_level"])
                    self.logger.record_mean("terrain/episode_level", info.get("episode_level", info["terrain_level"]))
                if "friction" in info:
                    self.logger.record_mean("terrain/friction", info["friction"])
            if "x_velocity" in info:
                self.logger.record_mean("walk/x_velocity", info["x_velocity"])
            if info.get("r_clearance"):
                self.logger.record_mean("walk/r_clearance", info["r_clearance"])
        return True


def _base_vec_env(env):
    while hasattr(env, "venv"):  # VecNormalize & Co. auspacken
        env = env.venv
    return env


class LiveViewCallback(BaseCallback):
    """Zeigt die laufende Trainings-Episode (Umgebung Nr. 0) live in einem MuJoCo-Fenster.

    Man sieht genau das, was der Agent gerade ausprobiert (inkl. Zufallsrauschen zum Erkunden).
    Jedes Umfallen beendet die Episode, er startet dann neu.
    speed: 0 = so schnell wie möglich, 1 = Echtzeit, 0.5 = halbe Geschwindigkeit, ...
    """

    def __init__(self, speed=0.0):
        super().__init__()
        self.speed = speed
        self.viewer = None
        self.episode = 0
        self.best_distance = 0.0
        self.last_distances = []

    def _on_training_start(self):
        from live_view import LiveViewer
        self.base = _base_vec_env(self.training_env).envs[0].unwrapped
        self.viewer = LiveViewer(self.base.model, self.base.data)

    def _on_step(self) -> bool:
        if self.viewer is None or not self.viewer.running:
            return True
        info = self.locals["infos"][0]
        dist = info.get("x_position", 0.0)
        if self.locals["dones"][0]:
            self.viewer.update_terrain(self.base)
            self.episode += 1
            self.best_distance = max(self.best_distance, dist)
            self.last_distances = (self.last_distances + [dist])[-20:]
        avg = np.mean(self.last_distances) if self.last_distances else 0.0
        self.viewer.show(
            ["Trainingsschritt", "Versuch Nr.", "Zeit im Versuch", "Distanz jetzt", "Ø letzte 20", "Bestwert"],
            [f"{self.num_timesteps:,}".replace(",", "'"), str(self.episode + 1), f"{self.base.data.time:.1f} s",
             f"{dist:+.2f} m", f"{avg:+.2f} m", f"{self.best_distance:+.2f} m"],
            realtime_dt=self.base.dt / self.speed if self.speed > 0 else None,
        )
        return True

    def _on_training_end(self):
        if self.viewer is not None:
            self.viewer.close()


def safe_replace(tmp, dst, tries=20, wait=0.5):
    """os.replace mit Wiederholen. Unter Windows schlägt das Ersetzen fehl, solange ein anderer
    Prozess die Zieldatei offen hat (watch.py/race.py beim Laden, Virenscanner). Dann kurz warten
    und nochmals versuchen; klappt es gar nicht, dieses eine Speichern auslassen statt abzustürzen."""
    for i in range(tries):
        try:
            os.replace(tmp, dst)
            return True
        except PermissionError:
            time.sleep(wait)
    print(f"Warnung: {os.path.basename(dst)} ist gesperrt, Speichern diesmal übersprungen")
    return False


def restore_eval_history(eval_cb, run_dir):
    """--resume: bisherige Auswertungen und Bestwert übernehmen. Sonst überschreibt EvalCallback
    eval/evaluations.npz mit nur den neuen Werten, und die erste Auswertung gilt immer als neuer Bestwert
    (best_model.zip würde durch ein evtl. schlechteres Modell ersetzt)."""
    path = os.path.join(run_dir, "eval", "evaluations.npz")
    if not os.path.exists(path):
        return
    with np.load(path) as d:
        eval_cb.evaluations_timesteps = list(d["timesteps"])
        eval_cb.evaluations_results = [list(r) for r in d["results"]]
        eval_cb.evaluations_length = [list(r) for r in d["ep_lengths"]]
    if eval_cb.evaluations_results:
        eval_cb.best_mean_reward = float(max(np.mean(r) for r in eval_cb.evaluations_results))
        print(f"Auswertungen übernommen: {len(eval_cb.evaluations_results)}, Bestwert {eval_cb.best_mean_reward:.1f}")


class SaveLatest(BaseCallback):
    """Speichert regelmässig latest_model.zip (+ Normalisierung) – dafür schaut watch.py live zu."""

    def __init__(self, run_dir, every):
        super().__init__()
        self.run_dir, self.every = run_dir, every

    def _on_step(self) -> bool:
        if self.n_calls % self.every == 0:
            tmp = os.path.join(self.run_dir, "latest_model_tmp.zip")
            self.model.save(tmp)  # erst fertig schreiben, dann umbenennen -> watch.py liest nie halbe Dateien
            safe_replace(tmp, os.path.join(self.run_dir, "latest_model.zip"))
            vn = self.model.get_vec_normalize_env()
            if vn is not None:
                vn.save(os.path.join(self.run_dir, "latest_vecnormalize.pkl"))
        return True


class ProgressVideo(BaseCallback):
    """Nimmt alle `every` Schritte ein kurzes Video mit dem aktuellen Stand auf -> runs/<name>/videos/.

    Immer gleicher Startzustand (fester Seed) und deterministische Policy, damit die Videos
    direkt vergleichbar sind. Zu Beginn eines neuen Laufs gibt es zusätzlich ein Video bei Schritt 0.
    """

    def __init__(self, run_dir, every=200_000, max_steps=500, seed=12345, scene="flat", reward=None):
        super().__init__()
        self.scene, self.reward = scene, reward or {}
        self.dir = os.path.join(run_dir, "videos")
        self.every, self.max_steps, self.seed = every, max_steps, seed
        self.next_at = None
        self.env = None

    def _on_training_start(self):
        os.makedirs(self.dir, exist_ok=True)
        self.next_at = (self.num_timesteps // self.every + 1) * self.every
        if self.num_timesteps == 0:
            self._record()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_at:
            self._record()
            self.next_at += self.every
        return True

    def _record(self):
        try:
            import imageio
            if self.env is None:
                self.env = RoboWalkerEnv(scene=self.scene, **self.reward, **terrain_fixed(self.scene),
                                         render_mode="rgb_array", width=512, height=384)  # durch 16 teilbar (ffmpeg)
            vn = self.model.get_vec_normalize_env()
            obs, _ = self.env.reset(seed=self.seed)
            frames, dist = [self.env.render()], 0.0
            for _ in range(self.max_steps):
                o = vn.normalize_obs(obs) if vn is not None else obs
                action, _ = self.model.predict(o, deterministic=True)
                obs, _, term, _, info = self.env.step(action)
                frames.append(self.env.render())
                dist = info["x_position"]
                if term:
                    break
            secs = (len(frames) - 1) * self.env.dt
            path = os.path.join(self.dir, f"step_{self.num_timesteps:08d}.mp4")
            imageio.mimsave(path, frames, fps=self.env.metadata["render_fps"])
            print(f"Video: {os.path.basename(path)}  ({secs:.1f} s, Distanz {dist:+.2f} m)")
            self.logger.record("video/distance_x", dist)
            self.logger.record("video/seconds_upright", secs)
        except Exception as e:  # ein Videofehler soll nie das Training abbrechen
            print(f"Video bei Schritt {self.num_timesteps} fehlgeschlagen: {e}")

    def _on_training_end(self):
        if self.env is not None:
            self.env.close()


REPLAY_BUFFER = "replay_buffer.npz"
_RB_FIELDS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")


def save_replay_buffer(model, run_dir):
    """SAC-Erfahrungsspeicher sichern – nur der gefüllte Teil (SB3 würde den ganzen leeren
    1-Mio.-Puffer mitschreiben, ~900 MB). Atomar: erst fertig schreiben, dann umbenennen."""
    rb = model.replay_buffer
    n = rb.size()
    data = {f: getattr(rb, f)[:n] for f in _RB_FIELDS}
    tmp = os.path.join(run_dir, "replay_buffer_tmp.npz")
    np.savez(tmp, pos=rb.pos, full=rb.full, **data)
    safe_replace(tmp, os.path.join(run_dir, REPLAY_BUFFER))


def load_replay_buffer(model, path):
    rb = model.replay_buffer
    with np.load(path) as d:
        n = len(d["observations"])
        for f in _RB_FIELDS:
            getattr(rb, f)[:n] = d[f]
        rb.pos, rb.full = int(d["pos"]), bool(d["full"])
    return rb.size()


class SaveReplayBuffer(BaseCallback):
    """Sichert regelmässig den Replay-Buffer (nur SAC), damit --resume nach einem Absturz nicht leer startet.

    Die Datei wächst bis ca. 900 MB (voller Puffer), darum seltener als latest_model und immer überschrieben.
    """

    def __init__(self, run_dir, every):
        super().__init__()
        self.run_dir, self.every = run_dir, every

    def _on_step(self) -> bool:
        if self.n_calls % self.every == 0:
            save_replay_buffer(self.model, self.run_dir)
        return True


def terrain_fixed(scene):
    """Videos und Eval auf Zufallsgelände: feste mittlere Schwierigkeit, damit sie vergleichbar bleiben
    (das Training selbst nutzt den Lehrplan)."""
    return {"terrain_level": 0.5} if scene == "terrain" else {}


def init_source(path):
    """--init-from: Lauf-Ordner (neuester Stand) ODER eine bestimmte .zip (z. B. ein Checkpoint).
    Gibt (model_zip, vecnormalize_pkl | None, lauf_ordner) zurück."""
    path = os.path.abspath(path)
    if path.endswith(".zip"):
        run_dir = os.path.dirname(path)
        if os.path.basename(run_dir) == "checkpoints":
            run_dir = os.path.dirname(run_dir)
        steps = os.path.basename(path).split("_")[-2] if path.endswith("_steps.zip") else None
        vn = os.path.join(os.path.dirname(path), f"model_vecnormalize_{steps}_steps.pkl") if steps else None
        return path, vn, run_dir
    src, vn = newest_saved_state(path)
    return src, vn, path


def load_expanded(algo_cls, src, env, run_dir, seed, device):
    """Gewichte übernehmen, auch wenn die neue Umgebung MEHR Beobachtungswerte hat (z. B. Höhenkarte).

    Die zusätzlichen Eingänge werden hinten angehängt und bekommen in der ersten Schicht Gewicht 0.
    Damit verhält sich das Netz anfangs exakt wie vorher (auf ebenem Boden ist die Höhenkarte 0)
    und lernt die neuen Eingänge erst nach und nach zu nutzen. Nur SAC.
    """
    old = algo_cls.load(src, device=device)
    old_obs = old.observation_space.shape[0]
    new_obs = env.observation_space.shape[0]
    if old_obs == new_obs:
        return algo_cls.load(src, env=env, device=device, tensorboard_log=os.path.join(run_dir, "tb")), False
    if algo_cls is not SAC or new_obs < old_obs:
        raise SystemExit(f"Beobachtung {old_obs} -> {new_obs} Werte: nur für SAC und nur Erweitern möglich")
    model = build_model("sac", env, run_dir, seed, device)
    act = env.action_space.shape[0]
    new_sd, old_sd = model.policy.state_dict(), old.policy.state_dict()
    for k, v in new_sd.items():
        o = old_sd[k]
        if o.shape == v.shape:
            v.copy_(o)
        elif v.dim() == 2 and o.shape[1] == old_obs:                 # Actor: Eingang = Beobachtung
            v.zero_()
            v[:, :old_obs] = o
        elif v.dim() == 2 and o.shape[1] == old_obs + act:           # Critic: Eingang = Beobachtung + Aktion
            v.zero_()
            v[:, :old_obs] = o[:, :old_obs]
            v[:, new_obs:] = o[:, old_obs:]
        else:
            raise SystemExit(f"Kann {k} nicht übertragen: {tuple(o.shape)} -> {tuple(v.shape)}")
    model.policy.load_state_dict(new_sd)
    with torch.no_grad():
        model.log_ent_coef.copy_(old.log_ent_coef)  # gleiche Erkundungs-Stärke wie zuletzt
    return model, True


class PolicyWarmupSAC(SAC):
    """SAC, der auch in der Aufwärmphase die Policy fragt statt Zufallsaktionen zu nehmen."""

    def _sample_action(self, learning_starts, *args, **kwargs):
        return super()._sample_action(0, *args, **kwargs)


def protect_pretrained(model, actor_warmup, lr=None, learning_starts=None, fixed_ent=False):
    """Feintuning (--init-from, SAC): das übernommene Können nicht gleich zu Beginn zerstören.

    1. Aufwärmphase (learning_starts) mit der ÜBERNOMMENEN Policy statt mit Zufallsaktionen. Sonst
       enthält der leere Replay-Buffer anfangs nur Stürze, und die ersten Lernschritte machen aus einem
       gehenden Bot innert weniger tausend Schritte einen, der sofort fällt (so passiert am 18.11. bei
       sac_v4a/sac_v4b: ab Schritt 10'000 nur noch ca. 0,9 s pro Episode).
    2. Actor (und Entropie-Gewicht) bleiben die ersten `actor_warmup` Schritte eingefroren: nur der
       Critic lernt, damit er sich zuerst an neue Szene und neue Eingänge (Höhenkarte) anpasst.
    """
    model.__class__ = PolicyWarmupSAC  # Aufwärmen mit der Policy (Klasse wird nicht mitgespeichert)

    def freeze(opt):
        step = opt.step
        opt.step = lambda *a, **k: step(*a, **k) if model.num_timesteps >= actor_warmup else None

    freeze(model.actor.optimizer)
    if getattr(model, "ent_coef_optimizer", None) is not None:
        if fixed_ent:  # Erkundungsstärke bleibt beim übernommenen Wert
            model.ent_coef_optimizer.step = lambda *a, **k: None
        else:
            freeze(model.ent_coef_optimizer)
    if lr:  # kleinere Lernrate: vorsichtig anpassen statt neu lernen
        model.learning_rate = lr
        model._setup_lr_schedule()
    if learning_starts is not None:
        model.learning_starts = learning_starts


def newest_saved_state(run_dir):
    """Neuesten gespeicherten Stand finden: final_model, latest_model oder letzter Checkpoint.

    Nach einem harten Abbruch (Terminal zu, Absturz) ist final_model.zip von einer FRÜHEREN Sitzung –
    darum zählt das Änderungsdatum, nicht der Dateiname. Gibt (model_zip, vecnormalize_pkl | None) zurück.
    """
    candidates = [
        (os.path.join(run_dir, "final_model.zip"), os.path.join(run_dir, "vecnormalize.pkl")),
        (os.path.join(run_dir, "latest_model.zip"), os.path.join(run_dir, "latest_vecnormalize.pkl")),
    ]
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if os.path.isdir(ckpt_dir):
        for f in os.listdir(ckpt_dir):
            if f.startswith("model_") and f.endswith("_steps.zip"):
                steps = f.split("_")[-2]
                candidates.append((os.path.join(ckpt_dir, f),
                                   os.path.join(ckpt_dir, f"model_vecnormalize_{steps}_steps.pkl")))
    existing = [c for c in candidates if os.path.exists(c[0])]
    if not existing:
        raise FileNotFoundError(f"Kein gespeichertes Modell in {run_dir}")
    return max(existing, key=lambda c: os.path.getmtime(c[0]))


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


# Allrounder-Auswertung (--eval-mix): 8 Episoden mit fester Folge aus Gelände-Schwierigkeit und Reibung,
# ohne Stösse. So misst best_model.zip "kommt überall durch" statt nur eine einzige Schwierigkeit.
EVAL_MIX_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
EVAL_MIX_FRICTION = (0.9, 0.5, 0.9, 0.3, 1.1, 0.9, 0.6, 0.9)


def eval_kwargs(scene, reward, eval_mix):
    kw = {"scene": scene, **(reward or {})}
    if not eval_mix:
        return {**kw, **terrain_fixed(scene)}
    kw.update(push_force=0.0, level_mix=0.0, friction_cycle=EVAL_MIX_FRICTION)
    if scene == "terrain":
        kw["terrain_cycle"] = EVAL_MIX_LEVELS
    return kw


def build_envs(algo, n_envs, run_dir, seed, live=False, scene="flat", reward=None, eval_mix=False):
    monitor_dir = os.path.join(run_dir, "monitor")
    os.makedirs(monitor_dir, exist_ok=True)
    vec_cls = SubprocVecEnv if (n_envs > 1 and not live) else DummyVecEnv  # live: Env im Hauptprozess
    env = make_vec_env(
        make_env, n_envs=n_envs, seed=seed, vec_env_cls=vec_cls, env_kwargs={"scene": scene, **(reward or {})},
        monitor_dir=monitor_dir, monitor_kwargs={"info_keywords": ("x_position",), "override_existing": False},  # --resume: anhängen
    )
    eval_env = make_vec_env(make_env, n_envs=1, seed=seed + 1000,
                            env_kwargs=eval_kwargs(scene, reward, eval_mix))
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


def write_weights_md(run_dir, args, reward, n_envs):
    """runs/<name>/GEWICHTE.md: mit welchen Gewichten dieser Lauf trainiert – fürs spätere Archivieren.
    Wird nur beim ersten Start geschrieben; Beobachtungen danach von Hand ergänzen."""
    path = os.path.join(run_dir, "GEWICHTE.md")
    if os.path.exists(path):
        return
    name = os.path.basename(run_dir)
    changed = ", ".join(f"`{k}={v:g}`" for k, v in reward.items()) or "keine (Standard v2.1)"
    cmd = f"python train.py --name {name}" + (f" --reward {','.join(f'{k}={v:g}' for k, v in reward.items())}" if reward else "")
    text = f"""# Lauf `{name}`

Gestartet: {time.strftime('%d.%m.%Y %H:%M')}
Beschreibung: {args.note or '-'}

Abweichungen vom Standard-Reward v2.1: {changed}

Startbefehl: `{cmd}`

| Einstellung | Wert |
|---|---|
| Algorithmus | {args.algo.upper()} |
| Szene | {args.scene} |
| Umgebungen | {n_envs} |
| Seed | {args.seed} |
| Weitertrainiert von | {args.init_from or '- (frischer Start)'} |

## Reward-Gewichte

{reward_table(reward)}

Formel und Bedeutung der Terme: `README.md`, Abschnitt „Modell und Reward“.

## Beobachtungen

_(nach dem Training ergänzen: Videos, Tempo, Haltung, Vergleich mit anderen Läufen)_
"""
    open(path, "w", encoding="utf-8").write(text)


EXPERIMENTS_MD = os.path.join(HERE, "EXPERIMENTE.md")


def log_experiment(run_dir, args, reward):
    """Trägt einen NEUEN Lauf ins Startprotokoll am Ende von EXPERIMENTE.md ein (nicht bei --resume,
    nicht für Testläufe, deren Name mit '_' oder 'test' beginnt)."""
    name = os.path.basename(run_dir)
    if name.startswith(("_", "test")) or not os.path.exists(EXPERIMENTS_MD):
        return
    changed = ", ".join(f"{k}={v:g}" for k, v in reward.items()) or "Standard v2.1"
    rel = os.path.relpath(os.path.join(run_dir, "GEWICHTE.md"), HERE).replace(os.sep, "/")
    row = (f"| {time.strftime('%d.%m.%Y %H:%M')} | `{name}` | {changed} | {args.scene} | "
           f"{os.path.basename(args.init_from) if args.init_from else '-'} | {args.note or '-'} | [{rel}]({rel}) |\n")
    with open(EXPERIMENTS_MD, "a", encoding="utf-8") as f:
        f.write(row)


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
    p.add_argument("--scene", choices=SCENES, default=None,
                   help="Gelände (Standard: flat; bei --resume das Gelände des Laufs)")
    p.add_argument("--init-from", default=None,
                   help="neuer Lauf, startet mit den Gewichten aus diesem runs/<name>-Ordner (neuester Stand) "
                        "oder einer bestimmten .zip, z. B. runs/<name>/checkpoints/model_37200000_steps.zip")
    p.add_argument("--actor-warmup", type=int, default=300_000,
                   help="nur --init-from (SAC): so viele Schritte lernt zuerst nur der Critic, der Actor bleibt eingefroren")
    p.add_argument("--finetune-lr", type=float, default=1e-4,
                   help="nur --init-from: Lernrate fürs Feintuning (Training von Grund auf: 3e-4)")
    p.add_argument("--warmup-steps", type=int, default=100_000,
                   help="nur --init-from: so viele Schritte zuerst sammeln (mit der Policy), bevor gelernt wird")
    p.add_argument("--free-ent", action="store_true",
                   help="nur --init-from (SAC): Erkundungsstärke (ent_coef) wieder frei anpassen statt festhalten")
    p.add_argument("--live", action="store_true", help="Training live im MuJoCo-Fenster zeigen (macOS: mjpython)")
    p.add_argument("--live-speed", type=float, default=0.0, help="0 = max. Tempo, 1 = Echtzeit")
    p.add_argument("--video-every", type=int, default=200_000, help="alle N Schritte ein Video nach runs/<name>/videos/")
    p.add_argument("--no-video", action="store_true", help="keine Fortschritts-Videos aufnehmen")
    p.add_argument("--reward", default=None,
                   help="Reward-Variante, z.B. 'w_arm=0.15,w_air=5'. Nicht genannte Gewichte = Standard. "
                        f"Möglich: {', '.join(REWARD_DEFAULTS)}")
    p.add_argument("--eval-mix", action="store_true",
                   help="Allrounder-Auswertung: 8 Episoden über Schwierigkeit 0..0,7 und Reibung 0,3..1,1 (bestimmt best_model)")
    p.add_argument("--note", default="", help="kurze Beschreibung der Variante (landet in GEWICHTE.md)")
    p.add_argument("--threads", type=int, default=1,
                   help="PyTorch-Threads pro Lauf (1 = mehrere Läufe parallel bremsen sich nicht gegenseitig)")
    args = p.parse_args()

    if args.resume and args.init_from:
        p.error("--resume und --init-from schliessen sich aus")
    if args.resume and args.reward:
        p.error("--reward geht nicht mit --resume: ein Lauf behält seine Gewichte (aus config.json)")
    torch.set_num_threads(args.threads)
    try:
        reward = parse_reward(args.reward)
    except ValueError as e:
        p.error(str(e))
    if args.resume:
        run_dir = os.path.abspath(args.resume)
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
        args.algo = cfg["algo"]
        args.n_envs = args.n_envs or cfg["n_envs"]
        args.scene = args.scene or cfg.get("scene", "flat")
        args.init_from = cfg.get("init_from")  # Herkunft der Gewichte in config.json behalten
        # Gewichte des Laufs: 'reward_weights' (alle, Stand beim ersten Start), sonst nur die Abweichungen
        # 'reward' (ältere Läufe), sonst {} = Standard. So ändern spätere Standardwerte nie einen
        # laufenden Versuch.
        reward = cfg.get("reward_weights") or cfg.get("reward", {})
        args.note = args.note or cfg.get("note", "")
        for k in ("actor_warmup", "finetune_lr", "warmup_steps", "free_ent", "eval_mix"):
            if k in cfg:
                setattr(args, k, cfg[k])
    else:
        if args.init_from:
            args.init_from = os.path.abspath(args.init_from)
            args.algo = json.load(open(os.path.join(init_source(args.init_from)[2], "config.json")))["algo"]
        name = args.name or f"{args.algo}_{time.strftime('%Y%m%d_%H%M%S')}"
        run_dir = os.path.join(HERE, "runs", name)
        if os.path.exists(os.path.join(run_dir, "config.json")):
            p.error(f"runs/{name} gibt es schon (oder er läuft gerade). Fortsetzen mit --resume runs/{name}, "
                    f"neu starten erst nach Löschen des Ordners, sonst einen anderen --name wählen")
    args.scene = args.scene or "flat"
    n_envs = args.n_envs or (1 if args.algo == "sac" else 8)
    os.makedirs(run_dir, exist_ok=True)
    skip = ("live", "reward", "threads")
    full = {**REWARD_DEFAULTS, **reward}                                         # alle Gewichte
    reward = {k: v for k, v in full.items() if REWARD_DEFAULTS.get(k) != v}       # nur Abweichungen
    json.dump({**{k: v for k, v in vars(args).items() if not k.startswith(skip)}, "n_envs": n_envs,
               "reward": reward, "reward_weights": full},
              open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    write_weights_md(run_dir, args, reward, n_envs)
    if not args.resume:
        log_experiment(run_dir, args, reward)

    env, eval_env = build_envs(args.algo, n_envs, run_dir, args.seed, live=args.live, scene=args.scene, reward=full,
                               eval_mix=args.eval_mix)
    algo_cls = SAC if args.algo == "sac" else PPO

    if args.resume:
        last, vn = newest_saved_state(run_dir)
        if args.algo == "ppo" and vn is not None and os.path.exists(vn):
            env = VecNormalize.load(vn, env.venv)
        model = algo_cls.load(last, env=env, device=args.device)
        model.tensorboard_log = os.path.join(run_dir, "tb")  # gespeicherter Pfad kann von einem anderen Rechner stammen
        print(f"Fortsetzen ab {os.path.relpath(last, run_dir)} ({model.num_timesteps:,} Schritte)")
        if args.algo == "sac":
            rb = os.path.join(run_dir, REPLAY_BUFFER)
            if os.path.exists(rb):
                print(f"Replay-Buffer geladen ({load_replay_buffer(model, rb):,} Erfahrungen)")
            else:
                # Ohne gespeicherte Erfahrungen erst wieder sammeln, statt mit fast leerem Puffer zu lernen –
                # und zwar mit der eigenen Policy: Zufallsaktionen füllen den Puffer nur mit Stürzen und
                # verderben den Bot (Fehlstart 18.11.). Z. B. wenn ein Lauf ohne Replay-Buffer von einem
                # anderen Rechner kommt (runs/ in Git enthält keinen Replay-Buffer).
                # Wie Feintuning schützen: Mit kleinem, frischem Puffer passt sich der Critic zu stark an
                # wenige Daten an (Fehler 300 -> 700), die Erkundungsstärke verdoppelt sich, und der Actor
                # verlernt das Gehen. So passiert am 20.11. mit allen vier Mac-Läufen kurz nach 50'000 Schritten.
                now = model.num_timesteps
                protect_pretrained(model, now + 300_000, lr=1e-4, learning_starts=now + 100_000, fixed_ent=True)
                print("Kein Replay-Buffer gefunden – geschützt fortsetzen: 100'000 Schritte mit der eigenen Policy "
                      "sammeln, Actor 300'000 Schritte eingefroren, Lernrate 1e-4, Erkundung fest")
            if cfg.get("init_from") and "free_ent" in cfg:
                # Feintuning-Schutz gilt weiter: Erkundungsstärke fest (wird nicht mitgespeichert) und Actor
                # eingefroren, falls der Lauf noch in seiner Critic-Phase war.
                protect_pretrained(model, cfg.get("actor_warmup", 0), fixed_ent=not cfg["free_ent"])
                print(f"Feintuning-Schutz weiter aktiv: Erkundung {'frei' if cfg['free_ent'] else 'fest'}"
                      + (f", Actor eingefroren bis {cfg['actor_warmup']:,} Schritte"
                         if model.num_timesteps < cfg.get("actor_warmup", 0) else ""))
    elif args.init_from:
        # Gleicher Roboter -> gleiche Beobachtung/Aktionen -> Gewichte passen direkt.
        # Neuer Lauf: eigener Ordner, Schrittzähler ab 0, leerer Replay-Buffer (Erfahrungen der alten Szene
        # würden das Lernen in der neuen eher stören).
        src, vn, _ = init_source(args.init_from)
        if args.algo == "ppo" and vn is not None and os.path.exists(vn):
            env = VecNormalize.load(vn, env.venv)  # Normalisierung weiterverwenden und weiter anpassen
            env.training = True
        model, expanded = load_expanded(algo_cls, src, env, run_dir, args.seed, args.device)
        if args.algo == "sac":
            protect_pretrained(model, args.actor_warmup, args.finetune_lr, args.warmup_steps, not args.free_ent)
            print(f"Feintuning geschützt: Aufwärmen {args.warmup_steps} Schritte mit der übernommenen Policy, "
                  f"Actor die ersten {args.actor_warmup} Schritte eingefroren, Lernrate {args.finetune_lr:g}, "
                  f"Erkundung {'frei' if args.free_ent else 'fest'}")
        print(f"Starte mit Gewichten aus {os.path.relpath(src, HERE)} in Szene '{args.scene}'"
              + (f" – Netz erweitert auf {env.observation_space.shape[0]} Eingänge (neue Gewichte = 0)" if expanded else ""))
    else:
        model = build_model(args.algo, env, run_dir, args.seed, args.device)

    eval_every = max(args.eval_every // n_envs, 1)
    callbacks = CallbackList(([LiveViewCallback(args.live_speed)] if args.live else []) + [
        WalkStatsCallback(),
        SaveLatest(run_dir, every=max(20_000 // n_envs, 1)),
        *([SaveReplayBuffer(run_dir, every=100_000)] if args.algo == "sac" else []),
        *([] if args.no_video else [ProgressVideo(run_dir, every=args.video_every, scene=args.scene, reward=full)]),
        CheckpointCallback(save_freq=max(200_000 // n_envs, 1), save_path=os.path.join(run_dir, "checkpoints"),
                           name_prefix="model", save_vecnormalize=True),
        (eval_cb := EvalCallback(eval_env, n_eval_episodes=8 if args.eval_mix else 5, eval_freq=eval_every, deterministic=True,
                     best_model_save_path=run_dir, log_path=os.path.join(run_dir, "eval"),
                     callback_on_new_best=SaveVecNormalizeOnBest(os.path.join(run_dir, "best_vecnormalize.pkl")))),
    ])
    if args.resume:
        restore_eval_history(eval_cb, run_dir)

    if reward:
        print("Reward-Variante: " + ", ".join(f"{k}={v:g}" for k, v in reward.items()))
    print(f"Training {args.algo.upper()} | Szene {args.scene} | {args.steps:,} Schritte | {n_envs} Umgebung(en) | Ordner: {run_dir}")
    t0 = time.time()
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks,
                    reset_num_timesteps=not args.resume, tb_log_name=args.algo)
    except KeyboardInterrupt:
        print("\nAbgebrochen – speichere aktuellen Stand ...")
    model.save(os.path.join(run_dir, "final_model"))
    if isinstance(env, VecNormalize):
        env.save(os.path.join(run_dir, "vecnormalize.pkl"))
    if args.algo == "sac":
        print("Speichere Replay-Buffer ...")
        save_replay_buffer(model, run_dir)
    env.close()
    print(f"Fertig nach {(time.time() - t0) / 60:.1f} min. Ergebnisse: {run_dir}")


if __name__ == "__main__":
    main()
