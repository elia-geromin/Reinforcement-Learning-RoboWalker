"""
Wie menschlich ist der Gang? Misst Kennzahlen des Gangbilds und stellt sie Richtwerten für Menschen gegenüber.

    python gangbild.py runs/ppo_mensch_a runs/sac_v3e          # best_model, 10 Episoden à 20 s, Start im Stand
    python gangbild.py runs/ppo_mensch_a --model latest --video mensch.mp4

Die ersten 3 s (Anlaufen) zählen nicht. Kurven-Ähnlichkeit = Korrelation des mittleren Gelenkverlaufs über einen
Schrittzyklus mit gangreferenz.py. Für ppo_mensch_* ist das die Trainingsvorgabe selbst, also kein unabhängiger
Beweis; unabhängiger sind Schrittlänge, Schrittzahl, Doppelstand und Symmetrie.
"""
import argparse
import json
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from stable_baselines3 import PPO, SAC

from gangreferenz import joint_table
from robowalker_env import load_vecnormalize, make_env, reward_from_run

HUMAN = {"ohne Sturz %": "100", "Tempo m/s": "1.2-1.4", "Schritte/s": "1.8-2.0", "Schrittlänge m": "0.6-0.75",
         "Knie-Umfang l °": "ca. 60", "Knie-Umfang r °": "ca. 60", "Hüft-Umfang °": "ca. 40", "Knöchel-Umfang °": "25-30",
         "Arm-Umfang °": "20-40", "Standphase %": "60-62", "Doppelstand %": "20-25", "Flugphase %": "0",
         "Neigung °": "< 5", "Asymmetrie Schritt %": "< 5", "Kurve Hüfte": "1", "Kurve Knie": "1", "Kurve Knöchel": "1"}


def load(run, which):
    cls = SAC if json.load(open(os.path.join(run, "config.json")))["algo"] == "sac" else PPO
    model = cls.load(os.path.join(run, f"{which}_model.zip"), device="cpu")
    vn = os.path.join(run, "vecnormalize.pkl" if which == "final" else f"{which}_vecnormalize.pkl")
    if os.path.exists(vn):
        vn = load_vecnormalize(vn)
        vn.training = False
        return model, vn
    return model, None


def measure(run, which="best", episodes=10, video=None, skip=150):
    model, vn = load(run, which)
    kw = {**reward_from_run(run), "push_force": 0.0, "friction_min": 0.0}
    env = make_env(scene="flat", render_mode="rgb_array" if video else None, **kw)
    b = env.unwrapped
    adr = {n: b.model.jnt_qposadr[b.model.joint(n).id] for s in "lr" for n in
           (f"hip_{s}_y", f"knee_{s}", f"ankle_{s}_y", f"shoulder_{s}_y")}
    rows, curves, frames, fell = [], {"hip": [], "knee": [], "ankle": []}, [], 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        q, con, x, tilt, footx = [], [], [], [], []
        while True:
            a, _ = model.predict(vn.normalize_obs(obs) if vn else obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            q.append(b.data.qpos.copy()); con.append(info["foot_contact"]); x.append(info["x_position"])
            tilt.append(info["tilt_deg"]); footx.append(b.data.xpos[b.foot_bodies, 0].copy())
            if video and ep == 0:
                frames.append(env.render())
            if term or trunc:
                break
        fell += term
        if len(q) < skip + 100:
            continue
        q, con, x, footx = (np.array(v)[skip:] for v in (q, con, x, footx))
        T = len(q) * b.dt
        # Aufsetzen = Kontakt nach mind. 0,1 s ohne Kontakt
        strikes = [[t for t in range(5, len(con)) if con[t, k] and not con[t - 5:t, k].any()] for k in (0, 1)]
        deg = {n: np.degrees(q[:, i]) for n, i in adr.items()}
        rng = lambda n: np.ptp(np.percentile(deg[n], [1, 99]))
        n = len(strikes[0]) + len(strikes[1])
        sl = [np.mean([footx[t, k] - footx[t, 1 - k] for t in strikes[k]]) if strikes[k] else 0 for k in (0, 1)]
        rows.append([(x[-1] - x[0]) / T, n / T, (x[-1] - x[0]) / max(n, 1), rng("knee_l"), rng("knee_r"),
                     (rng("hip_l_y") + rng("hip_r_y")) / 2, (rng("ankle_l_y") + rng("ankle_r_y")) / 2,
                     (rng("shoulder_l_y") + rng("shoulder_r_y")) / 2, 100 * con.mean(), 100 * con.all(1).mean(),
                     100 * (~con.any(1)).mean(), np.mean(tilt[skip:]),
                     100 * abs(sl[0] - sl[1]) / max(abs(np.mean(sl)), 1e-6)])
        for k, s in enumerate("lr"):
            for t0, t1 in zip(strikes[k][:-1], strikes[k][1:]):
                g = np.linspace(t0, t1, 101)
                for j in curves:
                    name = f"{j}_{s}" if j == "knee" else f"{j}_{s}_y"
                    curves[j].append(np.interp(g, np.arange(len(q)), deg[name]))
    out = dict(zip(list(HUMAN)[1:14], np.mean(rows, 0))) if rows else {}
    out["ohne Sturz %"] = 100 * (1 - fell / episodes)
    tab = joint_table()
    for j, label in (("hip", "Kurve Hüfte"), ("knee", "Kurve Knie"), ("ankle", "Kurve Knöchel")):
        if curves[j]:
            ref = tab[f"{j}_l" if j == "knee" else f"{j}_l_y"]
            out[label] = np.corrcoef(np.mean(curves[j], 0)[:100], ref[::2])[0, 1]
    if video:
        import imageio
        imageio.mimsave(video, frames, fps=50)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--model", default="best", choices=["best", "latest", "final"])
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--video", default=None, help="MP4 der ersten Episode (nur bei einem Lauf)")
    a = p.parse_args()
    res = [measure(r, a.model, a.episodes, a.video if len(a.runs) == 1 else None) for r in a.runs]
    names = [os.path.basename(r.rstrip("/")) for r in a.runs]
    print("| | " + " | ".join(names) + " | Mensch |\n|---|" + "---|" * (len(names) + 1))
    for k, h in HUMAN.items():
        print(f"| {k} | " + " | ".join(f"{r[k]:.2f}" if k in r else "-" for r in res) + f" | {h} |")
