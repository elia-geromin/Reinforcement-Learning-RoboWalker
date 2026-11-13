"""
RoboWalker – Gymnasium-Umgebung (MuJoCo) für das RL-Projekt.

Aufgabe:  Der Humanoide soll möglichst schnell in +x-Richtung laufen, ohne umzufallen.

Beobachtung (51 Werte)
    qpos[2:]   Höhe des Torsos ÜBER DEM BODEN darunter, Orientierung (Quaternion),
               20 Gelenkwinkel                                              (25)
    qvel       Geschwindigkeiten: Torso linear+angular (6), 20 Gelenke       (26)
    -> x/y-Position wird weggelassen, damit die Policy ortsunabhängig ist.

Aktion (20 Werte in [-1, 1])
    Ein Wert pro Motor; Drehmoment = Aktion * gear (siehe humanoid.xml).

Belohnung pro Schritt (Standardgewichte in Klammern)
    r =  w_forward * v_x      (2.0)     Vorwärtsgeschwindigkeit des Schwerpunkts, m/s
       + w_healthy            (2.0)     Bonus fürs Nicht-Umfallen
       + w_upright * up_z     (0.5)     Torso aufrecht: z-Komponente der Torso-Hochachse
       - w_ctrl * sum(a^2)    (0.05)    Energie-/Kraftaufwand
       - w_lateral * |v_y|    (0.2)     seitliches Abdriften

    Pro Schritt etwa: stehen 2.5 | gehen 1 m/s 4.5 | rennen 3 m/s 8.5.
    Umfallen beendet die Episode und kostet alle künftigen Boni -> sich nach vorne
    fallen lassen lohnt sich nicht.

Szenen (scenes.py): flat, rough, slope, stairs, ice – gleicher Roboter, anderes Gelände.
    Beobachtung und Aktionen sind überall gleich -> Gewichte übertragbar.

Episodenende
    terminated: Torso-Höhe über Boden ausserhalb [min_height, max_height]  (= umgefallen)
    truncated : nach max_episode_steps (Standard 1000 Schritte = 20 s)
"""

from __future__ import annotations

import os

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from scenes import TERRAIN_GROUP, build_model

DEFAULT_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "humanoid.xml")


class RoboWalkerEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str = DEFAULT_XML,
        scene: str = "flat",
        frame_skip: int = 4,              # 4 x 5 ms = 20 ms pro Aktion (50 Hz)
        w_forward: float = 2.0,           # Laufen/Rennen soll sich klar mehr lohnen als Stehen
        w_healthy: float = 2.0,           # früher 5.0 -> Stehenbleiben war fast so gut wie Laufen
        w_upright: float = 0.5,
        w_ctrl: float = 0.05,             # weniger Strafe für Kraft, damit schnelles Laufen möglich ist
        w_lateral: float = 0.2,
        min_height: float = 0.75,         # Torso steht normal auf 1.15 m
        max_height: float = 2.0,
        reset_noise: float = 0.01,
        render_mode: str | None = None,
        width: int = 640,
        height: int = 480,
    ):
        self.scene = scene
        self.model = build_model(xml_path, scene)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip

        self.w_forward, self.w_healthy, self.w_upright = w_forward, w_healthy, w_upright
        self.w_ctrl, self.w_lateral = w_ctrl, w_lateral
        self.min_height, self.max_height = min_height, max_height
        self.reset_noise = reset_noise

        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._terrain_mask = np.zeros(6, dtype=np.uint8)
        self._terrain_mask[TERRAIN_GROUP] = 1
        self._ray_hit = np.zeros(1, dtype=np.int32)
        self.init_qpos = self.model.qpos0.copy()
        self.init_qvel = np.zeros(self.model.nv)

        nu = self.model.nu
        self.action_space = spaces.Box(-1.0, 1.0, shape=(nu,), dtype=np.float32)
        obs_dim = (self.model.nq - 2) + self.model.nv
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float64)

        self.render_mode = render_mode
        self._renderer = None
        self._width, self._height = width, height

    # ------------------------------------------------------------------ Helfer
    def _torso_height(self):
        """Torso-Höhe über dem Gelände direkt darunter (auf ebenem Boden = qpos[2])."""
        z = self.data.qpos[2]
        dist = mujoco.mj_ray(self.model, self.data, self.data.qpos[:3], np.array([0.0, 0.0, -1.0]),
                             self._terrain_mask, 1, -1, self._ray_hit)
        return z if dist < 0 else dist

    def _obs(self):
        qpos = self.data.qpos[2:].copy()
        qpos[0] = self._torso_height()
        return np.concatenate([qpos, np.clip(self.data.qvel, -50, 50)])

    def _com_xy(self):
        return self.data.subtree_com[self.torso_id][:2].copy()

    # ------------------------------------------------------------------ API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        n = self.reset_noise
        qpos = self.init_qpos + self.np_random.uniform(-n, n, self.model.nq)
        qvel = self.init_qvel + self.np_random.uniform(-n, n, self.model.nv)
        qpos[3:7] /= np.linalg.norm(qpos[3:7])  # Quaternion normiert halten
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        com_before = self._com_xy()
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        com_after = self._com_xy()

        vel = (com_after - com_before) / self.dt
        height = self._torso_height()
        up_z = self.data.xmat[self.torso_id][8]      # z-Komponente der Torso-z-Achse (1 = aufrecht)
        healthy = self.min_height < height < self.max_height

        r_forward = self.w_forward * vel[0]
        r_healthy = self.w_healthy if healthy else 0.0
        r_upright = self.w_upright * up_z
        c_ctrl = self.w_ctrl * float(np.sum(np.square(action)))
        c_lateral = self.w_lateral * abs(vel[1])
        reward = r_forward + r_healthy + r_upright - c_ctrl - c_lateral

        info = {
            "x_position": self.data.qpos[0],
            "x_velocity": vel[0],
            "height": height,
            "z_position": self.data.qpos[2],
            "r_forward": r_forward,
            "r_healthy": r_healthy,
            "r_upright": r_upright,
            "c_ctrl": c_ctrl,
            "c_lateral": c_lateral,
        }
        return self._obs(), reward, not healthy, False, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self._height, self._width)
        self._renderer.update_scene(self.data, camera="track")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def make_env(**kwargs):
    """Erstellt die Umgebung inkl. Zeitlimit (für Vektor-Envs und Subprozesse)."""
    return gym.wrappers.TimeLimit(RoboWalkerEnv(**kwargs), max_episode_steps=1000)


gym.register(
    id="RoboWalker-v0",
    entry_point=RoboWalkerEnv,
    max_episode_steps=1000,
)
