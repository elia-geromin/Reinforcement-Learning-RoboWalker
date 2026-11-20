"""
Leistungstest: Wie schnell trainiert RoboWalker auf diesem Rechner? – trainiert nichts Bleibendes.

Auf jedem Rechner einmal ausführen, die Ergebnisse landen in bench_results/<name>.json (versioniert),
danach auf einem Rechner vergleichen:

    python bench.py                       # alle Tests, ca. 5–10 min
    python bench.py --quick               # Kurztest, ca. 2 min
    python bench.py --label pc_windows    # eigener Name für die Ergebnisdatei
    python bench.py --compare             # alle Ergebnisse als Tabelle (+ bench_results/VERGLEICH.md)

Tests
    1. Physik      Simulationsschritte pro s mit Zufallsaktionen (flach / Zufallsgelände + Höhenkarte)
    2. SAC (CPU)   Trainingstempo wie train.py (1 Umgebung, Netz 256x256, 1 Lernschritt pro Schritt)
    3. Parallel    mehrere SAC-Läufe gleichzeitig: Tempo pro Lauf und gesamt (wie viele Läufe lohnen sich?)
    4. SAC (GPU)   dasselbe auf einer NVIDIA-Grafikkarte (CUDA), falls vorhanden
    5. MJX         Physik auf der Grafikkarte mit tausenden Robotern gleichzeitig (JAX), falls installiert;
                   prüft auch, ob das Zufallsgelände (Höhenfeld) in MJX geht

WICHTIG: Während des Tests keine Trainings laufen lassen, sonst sind die Zahlen zu tief
(die Systemlast wird zur Kontrolle mitgespeichert).
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "bench_results")
sys.path.insert(0, HERE)


# ----------------------------------------------------------------------------- Systeminfo
def cpu_name():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "win32":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True)
            return out.strip().splitlines()[0]
    except Exception:
        pass
    return platform.processor() or "unbekannt"


def system_info():
    import mujoco
    import torch
    info = {
        "datum": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "system": f"{platform.system()} {platform.release()}",
        "wsl": "microsoft" in platform.release().lower(),
        "cpu": cpu_name(),
        "kerne_logisch": os.cpu_count(),
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
    }
    try:
        info["last_vorher"] = round(os.getloadavg()[0], 2)  # 1-min-Last (nur macOS/Linux)
    except (AttributeError, OSError):
        info["last_vorher"] = None
    return info


# ----------------------------------------------------------------------------- 1. Physik
def bench_physics(steps):
    from robowalker_env import RoboWalkerEnv
    out = {}
    for key, kw in (("flat", dict(scene="flat")), ("terrain_scan", dict(scene="terrain", height_scan=1, terrain_level=0.5))):
        env = RoboWalkerEnv(**kw)
        env.reset(seed=0)
        t = time.perf_counter()
        for _ in range(steps):
            _, _, term, _, _ = env.step(env.action_space.sample())
            if term:
                env.reset()
        out[key] = round(steps / (time.perf_counter() - t))
    return out


# ----------------------------------------------------------------------------- 2.–4. SAC
def sac_speed(args):
    """Ein SAC-Lauf wie in train.py; misst Schritte/s NACH der Aufwärmphase (dann wird pro Schritt gelernt)."""
    steps, device, warm = args
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from robowalker_env import make_env

    torch.set_num_threads(1)  # wie train.py: mehrere Läufe bremsen sich nicht über Threads
    env = make_vec_env(make_env, n_envs=1, seed=0, env_kwargs={"scene": "flat"})
    model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=200_000, batch_size=256,
                learning_starts=warm, gamma=0.99, tau=0.005, train_freq=1, gradient_steps=1,
                policy_kwargs=dict(net_arch=[256, 256]), seed=0, device=device, verbose=0)

    class Timer(BaseCallback):
        t0 = None

        def _on_step(self):
            if self.t0 is None and self.num_timesteps >= warm + 50:
                self.t0 = time.perf_counter()
            return True

    timer = Timer()
    model.learn(total_timesteps=warm + 50 + steps, callback=timer)
    return steps / (time.perf_counter() - timer.t0)


def bench_parallel(ks, steps, warm):
    ctx = mp.get_context("spawn")  # funktioniert gleich auf macOS, Linux und Windows
    out = {}
    for k in ks:
        with ctx.Pool(k) as pool:
            speeds = pool.map(sac_speed, [(steps, "cpu", warm)] * k)
        out[str(k)] = {"pro_lauf": round(min(speeds), 1), "gesamt": round(sum(speeds), 1)}
        print(f"   {k} Läufe gleichzeitig: {min(speeds):6.1f} Schritte/s pro Lauf (langsamster), "
              f"{sum(speeds):7.1f} gesamt", flush=True)
    return out


# ----------------------------------------------------------------------------- 5. MJX
def bench_mjx(batches, iters):
    out = {"installiert": False}
    try:
        import jax
        import jax.numpy as jnp
        import mujoco
        from mujoco import mjx
    except Exception as e:
        out["fehler"] = f"nicht installiert ({type(e).__name__}): pip install \"jax[cuda12]\" mujoco-mjx (Linux/WSL)"
        return out
    from scenes import build_model
    xml = os.path.join(HERE, "humanoid.xml")
    out["installiert"] = True
    out["jax"] = jax.__version__
    out["geraete"] = [str(d) for d in jax.devices()]
    out["gpu"] = any(d.platform == "gpu" for d in jax.devices())

    # Zufallsgelände (Höhenfeld) in MJX?
    try:
        mjx.put_model(build_model(xml, "terrain"))
        out["terrain_hfield"] = "ok"
    except Exception as e:
        out["terrain_hfield"] = f"geht nicht: {type(e).__name__}: {str(e)[:160]}"

    try:
        m = build_model(xml, "flat")
        mx = mjx.put_model(m)
        d0 = mjx.put_data(m, mujoco.MjData(m))
        nu = m.nu

        def env_step(d, ctrl):  # wie RoboWalkerEnv: 4 Physikschritte pro Aktion
            d = d.replace(ctrl=ctrl)
            return jax.lax.fori_loop(0, 4, lambda _, x: mjx.step(mx, x), d)

        step = jax.jit(jax.vmap(env_step))
        speeds = {}
        for b in batches:
            d = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (b,) + x.shape), d0)
            key = jax.random.PRNGKey(0)
            ctrl = jax.random.uniform(key, (b, nu), minval=-1, maxval=1)
            d = step(d, ctrl)                       # kompilieren
            jax.block_until_ready(d.qpos)
            t = time.perf_counter()
            for i in range(iters):
                ctrl = jax.random.uniform(jax.random.fold_in(key, i), (b, nu), minval=-1, maxval=1)
                d = step(d, ctrl)
            jax.block_until_ready(d.qpos)
            speeds[str(b)] = round(b * iters / (time.perf_counter() - t))
            print(f"   MJX {b:5d} Roboter: {speeds[str(b)]:>10,} Schritte/s".replace(",", "'"), flush=True)
        out["schritte_pro_s"] = speeds
    except Exception as e:
        out["fehler"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


# ----------------------------------------------------------------------------- Vergleich
def fmt(x, unit=""):
    return "–" if x is None else f"{x:,.0f}{unit}".replace(",", "'")


def compare():
    files = sorted(glob.glob(os.path.join(RESULTS, "*.json")))
    if not files:
        print(f"Keine Ergebnisse in {RESULTS}")
        return
    rows = ["| Rechner | CPU | Kerne | Physik flach /s | Physik Gelände /s | SAC 1 Lauf | bester Parallel-Wert | SAC GPU | MJX (GPU) | MJX Gelände |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for f in files:
        r = json.load(open(f, encoding="utf-8"))
        i = r["info"]
        sac1 = r.get("sac_cpu")
        par = r.get("parallel") or {}
        best = max(par.items(), key=lambda kv: kv[1]["gesamt"]) if par else None
        gpu = r.get("sac_gpu") or {}
        mj = r.get("mjx") or {}
        mjs = (mj.get("schritte_pro_s") or {})
        mj_best = max(mjs.values()) if mjs else None
        last = f" (Last {i['last_vorher']})" if i.get("last_vorher") else ""
        rows.append(
            f"| {r['label']}{last} | {i['cpu']} | {i['kerne_logisch']} | {fmt(r['physik']['flat'])} "
            f"| {fmt(r['physik']['terrain_scan'])} | {fmt(sac1 and sac1 * 3600, ' /h')} "
            f"| {(fmt(best[1]['gesamt'] * 3600, ' /h') + f' mit {best[0]} Läufen') if best else '–'} "
            f"| {(fmt(gpu['schritte_pro_s'] * 3600, ' /h') if 'schritte_pro_s' in gpu else 'Fehler') if gpu else '–'} "
            f"| {fmt(mj_best, ' /s') if mj_best else (mj.get('fehler', '–')[:40] if mj else '–')} "
            f"| {mj.get('terrain_hfield', '–')[:30] if mj.get('installiert') else '–'} |")
    text = ("# Leistungsvergleich (bench.py)\n\nSAC-Werte = Trainingsschritte pro Stunde (wie train.py). "
            "MJX = nur Physik (ohne Lernen), Roboter gleichzeitig auf der Grafikkarte.\n"
            "Zum Vergleich: ein Trainingslauf braucht für gutes Gehen auf flachem Boden ca. 10–20 Mio. Schritte.\n\n"
            + "\n".join(rows) + "\n")
    print(text)
    open(os.path.join(RESULTS, "VERGLEICH.md"), "w", encoding="utf-8").write(text)
    print(f"Gespeichert: {os.path.join(RESULTS, 'VERGLEICH.md')}")


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="Kurztest (weniger Schritte, weniger Varianten)")
    p.add_argument("--label", default=None, help="Name der Ergebnisdatei (Standard: System + CPU)")
    p.add_argument("--compare", action="store_true", help="nur vorhandene Ergebnisse vergleichen")
    p.add_argument("--no-save", action="store_true", help="Ergebnis nicht speichern")
    p.add_argument("--skip", nargs="*", default=[], choices=["physik", "sac", "parallel", "gpu", "mjx"])
    args = p.parse_args()
    if args.compare:
        return compare()

    info = system_info()
    label = args.label or re.sub(r"[^a-z0-9]+", "_",
                                 f"{info['system'].split()[0]}_{'wsl_' if info['wsl'] else ''}{info['cpu']}".lower()).strip("_")
    print(f"System: {info['system']} | CPU: {info['cpu']} ({info['kerne_logisch']} logische Kerne) | "
          f"Python {info['python']} | MuJoCo {info['mujoco']} | torch {info['torch']}"
          f" | GPU: {info['gpu'] or ('Apple MPS' if info['mps'] else 'keine')}")
    if info["last_vorher"] and info["last_vorher"] > 1.5:
        print(f"ACHTUNG: Systemlast {info['last_vorher']} – laufen noch Trainings? Die Zahlen werden zu tief.")
    q = args.quick
    res = {"label": label, "quick": q, "info": info}
    steps, warm = (600, 300) if q else (2000, 1000)

    if "physik" not in args.skip:
        print("\n1. Physik (Zufallsaktionen) ...", flush=True)
        res["physik"] = bench_physics(2000 if q else 5000)
        print(f"   flach: {res['physik']['flat']} Schritte/s | Zufallsgelände + Höhenkarte: {res['physik']['terrain_scan']} Schritte/s")
    if "sac" not in args.skip:
        print("\n2. SAC-Training auf der CPU (1 Lauf) ...", flush=True)
        res["sac_cpu"] = round(sac_speed((steps, "cpu", warm)), 1)
        print(f"   {res['sac_cpu']:.1f} Schritte/s = {res['sac_cpu'] * 3600 / 1e6:.2f} Mio. pro Stunde "
              f"(10 Mio. Schritte in {10e6 / res['sac_cpu'] / 3600:.0f} h)")
    if "parallel" not in args.skip:
        n = os.cpu_count() or 2
        ks = [2, 4] if q else sorted({2, 4, max(2, n // 2), n})
        ks = [k for k in ks if k <= n]
        print(f"\n3. Mehrere SAC-Läufe gleichzeitig ({', '.join(map(str, ks))}) ...", flush=True)
        res["parallel"] = bench_parallel(ks, steps, warm)
    if "gpu" not in args.skip:
        import torch
        # nur NVIDIA (CUDA): Apple MPS kann kein float64, das SB3 hier für die Beobachtungen nutzt
        if torch.cuda.is_available():
            print("\n4. SAC-Training auf der Grafikkarte (cuda) ...", flush=True)
            try:
                s = sac_speed((steps, "cuda", warm))
                res["sac_gpu"] = {"geraet": "cuda", "schritte_pro_s": round(s, 1)}
                print(f"   {s:.1f} Schritte/s (CPU: {res.get('sac_cpu', '–')})")
            except Exception as e:
                res["sac_gpu"] = {"geraet": "cuda", "fehler": f"{type(e).__name__}: {str(e)[:200]}"}
                print(f"   Fehler: {res['sac_gpu']['fehler']}")
        else:
            print("\n4. SAC auf der Grafikkarte: keine NVIDIA-Grafikkarte (CUDA) gefunden – übersprungen")
    if "mjx" not in args.skip:
        print("\n5. MJX (Physik auf der Grafikkarte, JAX) ...", flush=True)
        try:
            res["mjx"] = bench_mjx([256, 1024] if q else [256, 1024, 4096], 10 if q else 30)
        except Exception as e:
            res["mjx"] = {"installiert": True, "fehler": f"{type(e).__name__}: {str(e)[:200]}"}
        if not res["mjx"]["installiert"] or "fehler" in res["mjx"]:
            print(f"   {res['mjx'].get('fehler')}")
        if res["mjx"].get("installiert"):
            print(f"   Geräte: {res['mjx']['geraete']} | Zufallsgelände in MJX: {res['mjx']['terrain_hfield']}")

    if not args.no_save:
        os.makedirs(RESULTS, exist_ok=True)
        path = os.path.join(RESULTS, f"{label}{'_quick' if q else ''}.json")
        json.dump(res, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"\nGespeichert: {path}\nVergleichen: python bench.py --compare")


if __name__ == "__main__":
    main()
