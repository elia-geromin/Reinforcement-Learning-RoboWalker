"""
RoboWalker – Gymnasium-Umgebung (MuJoCo) für das RL-Projekt.

Aufgabe:  Der Humanoide soll in +x-Richtung GEHEN (Zieltempo ca. 1,3 m/s), aufrecht, ruhig und
          möglichst menschenähnlich – nicht so schnell wie möglich rennen.

Beobachtung (51 Werte)
    qpos[2:]   Höhe des Torsos ÜBER DEM BODEN darunter, Orientierung (Quaternion),
               20 Gelenkwinkel                                              (25)
    qvel       Geschwindigkeiten: Torso linear+angular (6), 20 Gelenke       (26)
    -> x/y-Position wird weggelassen, damit die Policy ortsunabhängig ist.
    optional (height_scan=1, seit 18.11.2026): + 24 Werte Höhenkarte
    scan       Geländehöhe an 8 x 3 Punkten vor dem Roboter (x = -0,2 .. 1,2 m in Blickrichtung,
               y = -0,2 / 0 / 0,2 m), relativ zum Boden unter dem Torso, in m, begrenzt auf ±1.
               Auf ebenem Boden alles 0. Die "Augen" des Roboters für Stufen, Steine und Rampen.

Aktion (20 Werte in [-1, 1])
    Ein Wert pro Motor; Drehmoment = Aktion * gear (siehe humanoid.xml).

Belohnung pro Schritt (Reward v2.1, Standardgewichte in Klammern)
    + w_forward * min(v_x, v_target)          (3.0, 1.3 m/s)  vorwärts bis zum Zieltempo
    - w_overspeed * max(0, v_x - v_target)    (1.0)   zu schnell -> Abzug statt Bonus
    + w_healthy                               (2.5)   Bonus fürs Nicht-Umfallen
    + w_upright * exp(-(Neigung/0.3 rad)^2)   (1.0)   Torso aufrecht (5° ~ 0.97, 15° ~ 0.47)
    - w_heading * |Gier-Winkel Torso|         (0.5)   Oberkörper nach vorne gerichtet, nicht verdreht
    - w_angvel * |omega_Torso|^2              (0.005)  kein Wackeln/Schaukeln des Oberkörpers
    - w_ctrl * sum(a^2)                       (0.05)  Energie-/Kraftaufwand
    - w_smooth * sum((a - a_vorher)^2)        (0.02)  keine ruckartigen Motorwechsel
    - w_arm * Armabweichung^2                 (0.3)   Arme locker hängend statt steif ausgestreckt
    + w_air * clip(Luftzeit - 0.3 s, -0.1, 0.3) (10)  pro Fussaufsetzen: richtige Schritte statt Schlurfen
    - w_flight * (beide Füsse in der Luft)    (0.5)   Gehen statt Hüpfen/Rennen
    - w_slip * sum(v_Fuss_xy^2 bei Bodenkontakt) (0.2) Füsse rutschen nicht über den Boden
    - w_lateral * |v_y|                       (0.2)   seitliches Abdriften
    + w_knee * min(v_x/v_target, 1)           (0, optional, seit 17.11.2026)
             * Summe über Schwungbeine min(Kniewinkel / knee_target, 1)   (knee_target 1.0 rad ~ 57°)
                                                      Knie im Schwung beugen statt Stelzengang;
                                                      zählt nur bei Vorwärtstempo -> kein Belohnen fürs
                                                      Stehen mit angezogenem Bein

    r = Summe aller Terme (Reward v2.1; v2.0 kappte die Formungs-Terme bei 0 -> er lernte nur Stehen)

    Pro Schritt etwa: zufällig zappeln ~1 | stehen ~2,5 | gut gehen 1,3 m/s ~6,5 | rennen 3 m/s ~4,5.
    Umfallen beendet die Episode und kostet alle künftigen Boni.
    Begründung und Vergleich mit Reward v1: README.md, Abschnitt "Modell und Reward".

Szenen (scenes.py): flat, rough, slope, stairs, ice, parcours, terrain – gleicher Roboter, anderes Gelände.
    Beobachtung und Aktionen sind überall gleich -> Gewichte übertragbar.
    terrain: bei JEDER Episode neues Zufallsgelände (terrain.py). Schwierigkeit terrain_level:
             None = Lehrplan (startet bei 0 = ganz flach; kommt der Bot weiter als 60 % der Zieldistanz,
             +0,02, schafft er weniger als 25 %, -0,02), oder fester Wert 0..1 (Tests, Videos, Eval).

Allrounder-Optionen (Runde 5, seit 20.11.2026; alle standardmässig aus -> ältere Läufe unverändert)
    friction_min/max  Reibung des Geländes pro Episode zufällig in [friction_min, friction_max]
                      (0 = aus; z. B. 0.25..1.2 = Eis bis griffig)
    push_force        zufällige Stösse auf den Torso (N, 0 = aus), im Mittel alle push_every s, 0,1–0,2 s lang
    level_mix         Szene terrain: jede Episode eine zufällige Schwierigkeit in [0, Lehrplan + level_mix];
                      der Lehrplan steigt nur nach Erfolg auf mindestens seiner Stufe und sinkt nur nach
                      Misserfolg höchstens auf seiner Stufe (0 = aus: jede Episode genau auf der Lehrplan-Stufe)
    drill_mix         Szene terrain (Runde 8): Anteil der Trainings-Episoden als Hindernis-Übung: mehr Treppen
                      und Balken, deren Höhe zufällig 0,35–0,9 statt Lehrplan-Stufe (Treppe 8 cm, Parcours 6 cm
                      wie im Allrounder-Test). Diese Episoden zählen nicht für den Lehrplan. 0 = aus.
    stair_mix         Szene terrain: Anteil der Trainings-Episoden mit einer langen Treppe gleich nach dem Start
                      (terrain.staircase; 6–14 Stufen à 4–11 cm). Zählt nicht für den Lehrplan. 0 = aus.
    curr_safe         Lehrplan zählt "ohne Sturz weit genug" (35 % der Zieldistanz) als Erfolg statt Tempo
                      (60 % der Zieldistanz); Misserfolg = Sturz vor 60 %
    + w_clearance * min(v_x/v_target, 1) * Summe über Schwungbeine min(Fusshöhe über Gelände / clearance_target, 1)
                      (0, clearance_target 0.08 m) Füsse im Schwung anheben (Stufen, Balken, Steine)

Menschlicher Gang (seit 15.12.2026, Läufe ppo_mensch_*; alles standardmässig aus)
    gait_ref=1        Referenzbewegung aus gangreferenz.py (typische Gelenkwinkel des menschlichen Gangs) mit
                      fester Schrittuhr (gait_cycle s pro Doppelschritt). Beobachtung + 2 Werte am Ende:
                      sin/cos der Gangphase. Aktion = Abweichung vom Referenzwinkel (action_scale rad), ein
                      PD-Regler rechnet daraus die Drehmomente (gleiche Motorgrenzen wie sonst).
    + w_pose * exp(-2 * gewichtete Summe (Winkel - Referenz)^2)       Gelenkwinkel wie beim Menschen
    + w_jvel * exp(-0.02 * gewichtete Summe (Winkelgeschw. - Ref.)^2) Bewegungsfluss wie beim Menschen
    + w_phase * Anteil Füsse, die wie in der Referenz stehen/schwingen
    gait_lift=1       (braucht height_scan=1) Vorlage passt sich dem Gelände an: Liegt der Boden vor dem Schwungbein
                      höher als unter dem Standfuss, werden Hüfte und Knie der Vorlage stärker gebeugt (wie beim
                      Treppensteigen) und im nächsten Stand wieder gestreckt.
    follow_line=1     Spur halten: Sollrichtung zeigt auf einen Punkt 2 m voraus auf der Mittellinie y = 0. Lage und
                      Tempo des Torsos in der Beobachtung sind relativ zu dieser Richtung, ebenso c_heading und
                      c_lateral. Ohne das kennt er seine seitliche Position nicht und driftet von Treppe und Rampe.
    rsi               Anteil Episoden, die mitten im Gehen starten (Reference State Initialization), Rest im
                      Stand. Nur im Training; Eval, Videos und Tests starten immer im Stand.

Episodenende
    terminated: Torso-Höhe über Boden ausserhalb [min_height, max_height] oder Torso mehr als
                60° geneigt (= umgefallen)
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
        # --- Reward v2.1 (2026-11-14): ruhiges, menschenähnliches Gehen statt Rennen ---
        w_forward: float = 3.0,           # Bonus pro m/s, aber nur bis v_target (v2.0: 2.0)
        v_target: float = 1.3,            # Zieltempo Gehen (Mensch ~1,3-1,5 m/s); v1: unbegrenzt
        w_overspeed: float = 1.0,         # Abzug pro m/s über v_target
        w_healthy: float = 2.5,           # v2.0: 2.0; hoch genug, dass Leben auch mit Strafen positiv bleibt
        w_upright: float = 1.0,           # v1: 0.5 * up_z (zu schwach, er lehnte sich stark zurück)
        upright_sigma: float = 0.3,       # rad; Breite der Aufrecht-Glocke
        w_heading: float = 0.5,           # Torso soll nach vorne schauen (v1: nichts)
        w_angvel: float = 0.005,          # Torso-Drehgeschwindigkeit (v1: nichts, v2.0: 0.01)
        w_ctrl: float = 0.05,             # v1: 0.05, v2.0: 0.1 (zu hoch: Stehen allein kostete ~0.9)
        w_smooth: float = 0.02,           # Aktionsänderung (v1: nichts, v2.0: 0.05)
        w_arm: float = 0.3,               # Arme nahe Ruhehaltung (v1: nichts)
        w_air: float = 10.0,              # Luftzeit beim Fussaufsetzen (v1: nichts)
        air_target: float = 0.3,          # s; kürzere Schritte = Schlurfen -> Abzug
        w_flight: float = 0.5,            # beide Füsse in der Luft (v1: nichts)
        w_slip: float = 0.2,              # Fuss rutscht bei Bodenkontakt (v1: nichts)
        w_lateral: float = 0.2,
        w_knee: float = 0.0,              # Kniebeugung im Schwungbein (Standard aus -> alte Läufe unverändert)
        knee_target: float = 1.0,         # rad (~57°); Mensch beim Gehen ca. 60° im Schwung
        min_up_z: float = 0.5,            # Torso > 60° geneigt = umgefallen (v1: nur Höhe)
        min_height: float = 0.75,         # Torso steht normal auf 1.15 m
        max_height: float = 2.0,
        reset_noise: float = 0.01,
        height_scan: float = 0.0,         # 1 = Höhenkarte vor dem Roboter in der Beobachtung (seit 18.11.2026)
        # --- Allrounder (Runde 5, 20.11.2026), alle standardmässig aus ---
        friction_min: float = 0.0,        # >0: Gelände-Reibung pro Episode zufällig in [friction_min, friction_max]
        friction_max: float = 1.2,
        push_force: float = 0.0,          # N; >0: zufällige Stösse auf den Torso (Masse ca. 46 kg)
        push_every: float = 3.0,          # s; mittlerer Abstand zwischen Stössen
        level_mix: float = 0.0,           # terrain: Episoden-Schwierigkeit zufällig in [0, Lehrplan + level_mix]
        curr_safe: float = 0.0,           # 1: Lehrplan belohnt "ohne Sturz weit genug" statt Tempo
        drill_mix: float = 0.0,           # terrain: Anteil Hindernis-Übungen (Treppen/Balken in Testhöhe), Runde 8
        stair_mix: float = 0.0,           # terrain: Anteil Treppen-Übungen direkt nach dem Start
        w_clearance: float = 0.0,         # Fusshöhe im Schwung über dem Gelände
        clearance_target: float = 0.08,   # m; ab dieser Höhe volle Belohnung
        # --- Menschlicher Gang (15.12.2026), standardmässig aus ---
        gait_ref: float = 0.0,            # 1: Referenzbewegung + Schrittuhr + PD-Regler
        gait_cycle: float = 1.0,          # s pro Doppelschritt (1.0 -> ca. 1,18 m/s, 120 Schritte/min)
        action_scale: float = 0.4,        # rad; grösste Abweichung des Soll-Winkels von der Referenz
        w_pose: float = 0.0,
        w_jvel: float = 0.0,
        w_phase: float = 0.0,
        gait_lift: float = 0.0,           # 1: Vorlage hebt die Füsse passend zum Gelände vor dem Roboter
        follow_line: float = 0.0,         # 1: Spur auf der Mittellinie halten (Beobachtung relativ zur Sollrichtung)
        rsi: float = 0.0,                 # Anteil Trainings-Episoden mit Start mitten im Gehen
        terrain_cycle: tuple | None = None,   # nur Eval/Tests: feste Folge von Schwierigkeiten, eine pro Episode
        friction_cycle: tuple | None = None,  # nur Eval/Tests: feste Folge von Reibungen, eine pro Episode
        terrain_level: float | None = None,  # nur Szene terrain: None = Lehrplan, sonst feste Schwierigkeit 0..1
        render_mode: str | None = None,
        width: int = 640,
        height: int = 480,
    ):
        self.scene = scene
        self.model = build_model(xml_path, scene)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip

        self.w_forward, self.v_target, self.w_overspeed = w_forward, v_target, w_overspeed
        self.w_healthy, self.w_upright, self.upright_sigma = w_healthy, w_upright, upright_sigma
        self.w_heading, self.w_angvel = w_heading, w_angvel
        self.w_ctrl, self.w_smooth, self.w_arm = w_ctrl, w_smooth, w_arm
        self.w_air, self.air_target, self.w_flight, self.w_slip = w_air, air_target, w_flight, w_slip
        self.w_lateral, self.min_up_z = w_lateral, min_up_z
        self.w_knee, self.knee_target = w_knee, knee_target
        self.min_height, self.max_height = min_height, max_height
        self.reset_noise = reset_noise
        self.height_scan = bool(height_scan)
        self._scan_local = np.array([(x, y) for x in np.linspace(-0.2, 1.2, 8) for y in (-0.2, 0.0, 0.2)])
        # Zufallsgelände (Szene terrain)
        self._hfield_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_HFIELD, "terrain")
        self.terrain_fixed = terrain_level is not None
        self.terrain_level = float(terrain_level) if terrain_level is not None else 0.0
        self._last_x, self._episodes = 0.0, 0
        self._last_fell, self._ep_level = False, 0.0
        self.drill_mix, self._ep_drill, self.stair_mix = drill_mix, False, stair_mix
        self.level_mix, self.curr_safe = level_mix, bool(curr_safe)
        self.terrain_cycle = tuple(terrain_cycle) if terrain_cycle else None
        # Reibung und Stösse
        self.friction_min, self.friction_max = friction_min, friction_max
        self.friction_cycle = tuple(friction_cycle) if friction_cycle else None
        self._ground_geoms = np.where(self.model.geom_group == TERRAIN_GROUP)[0]
        if self.friction_min > 0 or self.friction_cycle:
            # Priorität: sonst nimmt MuJoCo die HÖHERE Reibung von Fuss (0.9) und Boden -> kein Eis
            self.model.geom_priority[self._ground_geoms] = 1
        self.friction = float(self.model.geom_friction[self._ground_geoms[0], 0]) if len(self._ground_geoms) else 0.9
        self.push_force, self.push_every = push_force, push_every
        self._push_left, self._push_vec = 0, np.zeros(3)
        self.w_clearance, self.clearance_target = w_clearance, clearance_target
        self._hfield_dirty = False

        self.gait_ref = bool(gait_ref)
        self.w_pose, self.w_jvel, self.w_phase, self.rsi = w_pose, w_jvel, w_phase, rsi
        self.action_scale, self._phase = action_scale, 0.0
        self.follow_line = bool(follow_line)
        self.gait_lift = bool(gait_lift)
        if self.gait_lift and not (self.gait_ref and self.height_scan):
            raise ValueError("gait_lift braucht gait_ref=1 und height_scan=1")
        if self.gait_ref:
            from gangreferenz import GaitReference
            self.ref = GaitReference(self.model, gait_cycle)
            jid = self.model.actuator_trnid[:, 0]
            self._act_q, self._act_v = self.model.jnt_qposadr[jid], self.model.jnt_dofadr[jid]
            self._gear = self.model.actuator_gear[:, 0].copy()
            # PD-Regler (Nm/rad, Nm s/rad) und Gewicht im Posen-Reward je Gelenkart
            table = {"abdomen": (200, 10, 0.7), "hip": (250, 10, 1.0), "knee": (250, 8, 1.0), "ankle": (100, 3, 0.7),
                     "shoulder": (50, 3, 0.4), "elbow": (30, 2, 0.3)}
            gains = np.array([table[self.model.joint(j).name.split("_")[0]] for j in jid], dtype=float)
            self._kp, self._kd, self._pose_w = gains.T
            names = [self.model.joint(j).name for j in jid]
            self._hip_act = np.array([names.index(f"hip_{s}_y") for s in "lr"])
            self._knee_act = np.array([names.index(f"knee_{s}") for s in "lr"])

        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._terrain_mask = np.zeros(6, dtype=np.uint8)
        self._terrain_mask[TERRAIN_GROUP] = 1
        self._ray_hit = np.zeros(1, dtype=np.int32)
        # Füsse: Bodenkontakt, Luftzeit, Rutschen
        self.foot_geoms = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"foot_{s}") for s in "lr"]
        self._knee_idx = np.array([self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"knee_{s}")]
                                   for s in "lr"])  # gleiche Reihenfolge wie die Füsse: [links, rechts]
        self.foot_bodies = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"foot_{s}") for s in "lr"]
        self._terrain_geom = self.model.geom_group == TERRAIN_GROUP
        # Arme: (qpos-Index, Ruhewinkel rad, Gewicht). Schulter seitlich (x) stark, Vor-/Rückschwung (y)
        # schwächer – Armschwingen soll möglich bleiben –, Ellbogen leicht gebeugt.
        arm = [("shoulder_l_x", 0.0, 1.0), ("shoulder_r_x", 0.0, 1.0),
               ("shoulder_l_y", 0.0, 0.5), ("shoulder_r_y", 0.0, 0.5),
               ("elbow_l", -0.4, 0.3), ("elbow_r", -0.4, 0.3)]
        self._arm_idx = np.array([self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                                  for n, _, _ in arm])
        self._arm_rest = np.array([r for _, r, _ in arm])
        self._arm_w = np.array([w for _, _, w in arm])
        self.init_qpos = self.model.qpos0.copy()
        self.init_qvel = np.zeros(self.model.nv)

        nu = self.model.nu
        self.action_space = spaces.Box(-1.0, 1.0, shape=(nu,), dtype=np.float32)
        obs_dim = (self.model.nq - 2) + self.model.nv + (len(self._scan_local) if self.height_scan else 0)
        obs_dim += 2 if self.gait_ref else 0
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

    def _ground_z(self, xy):
        """Geländehöhe an den Punkten xy [n, 2] per Strahl von oben; nichts getroffen -> -inf."""
        top = self.data.qpos[2] + 1.5
        down = np.array([0.0, 0.0, -1.0])
        dist = np.array([mujoco.mj_ray(self.model, self.data, np.array([x, y, top]), down,
                                       self._terrain_mask, 1, -1, self._ray_hit) for x, y in xy])
        return np.where(dist >= 0, top - dist, -np.inf)

    def _scan(self):
        """Höhenkarte vor dem Roboter, relativ zum Boden unter dem Torso (m, ±1)."""
        R = self.data.xmat[self.torso_id]
        yaw = np.arctan2(R[3], R[0])
        c, s = np.cos(yaw), np.sin(yaw)
        local = self._scan_local
        xy = self.data.qpos[:2] + np.column_stack([c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1]])
        ground_here = self.data.qpos[2] - self._torso_height()
        return np.clip(self._ground_z(xy) - ground_here, -1.0, 1.0)

    def _lift_reference(self):
        """Zusatzbeugung der Vorlage [20] für höheres Gelände voraus (gait_lift), aus der letzten Höhenkarte."""
        p = np.array([self._phase, (self._phase + 0.5) % 1.0])          # Phase je Bein, 0 = Ferse setzt auf
        ground = self.data.qpos[2] - self._height_now                    # Boden unter dem Torso
        ahead = self._last_scan.reshape(8, 3)[1:4][:, [2, 0]].max(axis=0) + ground   # x = 0..0,4 m, links/rechts
        sole = self.data.xpos[self.foot_bodies, 2] - 0.07
        out = np.zeros(self.model.nu)
        for k in (0, 1):
            if p[k] >= 0.6:      # Schwung: zügig auf die nötige Höhe
                goal = float(np.clip(ahead[k] - sole[1 - k], 0.0, 0.2))
                self._lift[k] += float(np.clip(goal - self._lift[k], -0.015, 0.03))
                f = float(np.clip((p[k] - 0.75) / 0.25, 0.0, 1.0))       # 0 = Schwungmitte, 1 = Aufsetzen
            else:                # Stand: Bein strecken und so den Körper auf die Stufe heben
                self._lift[k] = max(0.0, self._lift[k] - 0.2 * self.dt / (0.35 * self.ref.cycle))
                f = 1.0
            out[self._hip_act[k]] = -self._lift[k] * (3.5 + 2.0 * f)     # rad pro m; negativ = nach vorne
            out[self._knee_act[k]] = self._lift[k] * (7.0 + 6.0 * f)
        return out

    def _course(self):
        """Sollrichtung (rad): zum Punkt 2 m voraus auf der Mittellinie, höchstens ca. 23°."""
        return float(np.clip(-np.arctan2(self.data.qpos[1], 2.0), -0.4, 0.4)) if self.follow_line else 0.0

    def _obs(self):
        qpos = self.data.qpos[2:].copy()
        qpos[0] = self._height_now = self._torso_height()
        qvel = np.clip(self.data.qvel, -50, 50)
        if self.follow_line:                     # Welt um die Hochachse drehen: Sollrichtung wird zu +x
            a = -self._course()
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)]), self.data.qpos[3:7])
            qpos[1:5] = quat
            c, s = np.cos(a), np.sin(a)
            qvel[:2] = c * qvel[0] - s * qvel[1], s * qvel[0] + c * qvel[1]
        parts = [qpos, qvel]
        if self.height_scan:
            self._last_scan = self._scan()
            parts.append(self._last_scan)
        if self.gait_ref:
            parts.append([np.sin(2 * np.pi * self._phase), np.cos(2 * np.pi * self._phase)])
        return np.concatenate(parts)

    def _new_terrain(self):
        """Szene terrain: Lehrplan nachführen und neues Zufallsgelände erzeugen."""
        import terrain
        if not self.terrain_fixed and self.terrain_cycle is None and self._episodes > 0 and not self._ep_drill:
            goal = self.v_target * 20.0          # Distanz bei Zieltempo in 20 s
            if self.curr_safe:                   # vorsichtig, aber sicher ankommen zählt
                success = not self._last_fell and self._last_x > 0.35 * goal
                failure = self._last_fell and self._last_x < 0.6 * goal
            else:
                success, failure = self._last_x > 0.6 * goal, self._last_x < 0.25 * goal
            if self.level_mix > 0:               # nur Episoden auf (mind./höchstens) Lehrplan-Stufe zählen
                success = success and self._ep_level >= self.terrain_level - 1e-9
                failure = failure and self._ep_level <= self.terrain_level + 1e-9
            if success:
                self.terrain_level = min(1.0, self.terrain_level + 0.02)
            elif failure:
                self.terrain_level = max(0.0, self.terrain_level - 0.02)
        if self.terrain_cycle is not None:
            self._ep_level = float(self.terrain_cycle[self._episodes % len(self.terrain_cycle)])
        elif self.level_mix > 0 and not self.terrain_fixed:
            self._ep_level = float(self.np_random.uniform(0.0, min(1.0, self.terrain_level + self.level_mix)))
        else:
            self._ep_level = self.terrain_level
        training = not self.terrain_fixed and self.terrain_cycle is None
        self._ep_drill = training and self.drill_mix > 0 and self.np_random.random() < self.drill_mix
        if training and self.stair_mix > 0 and self.np_random.random() < self.stair_mix:
            self._ep_drill = True
            h = terrain.staircase(self.np_random)
        elif self._ep_drill:
            h = terrain.generate(self.np_random, self._ep_level, drill=True,
                                 obstacle_level=self.np_random.uniform(0.35, 0.9))
        else:
            h = terrain.generate(self.np_random, self._ep_level)
        adr = self.model.hfield_adr[self._hfield_id]
        self.model.hfield_data[adr:adr + h.size] = terrain.to_hfield(h)
        self._hfield_dirty = True

    def _foot_contacts(self):
        """[links, rechts]: berührt der Fuss gerade das Gelände?"""
        c = np.zeros(2, dtype=bool)
        for i in range(self.data.ncon):
            g1, g2 = self.data.contact[i].geom1, self.data.contact[i].geom2
            for k, fg in enumerate(self.foot_geoms):
                if (g1 == fg and self._terrain_geom[g2]) or (g2 == fg and self._terrain_geom[g1]):
                    c[k] = True
        return c

    def _com_xy(self):
        return self.data.subtree_com[self.torso_id][:2].copy()

    # ------------------------------------------------------------------ API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self._hfield_id >= 0:
            self._new_terrain()
        if self.friction_cycle is not None:
            self.friction = float(self.friction_cycle[self._episodes % len(self.friction_cycle)])
        elif self.friction_min > 0:
            self.friction = float(self.np_random.uniform(self.friction_min, self.friction_max))
        if self.friction_min > 0 or self.friction_cycle is not None:
            self.model.geom_friction[self._ground_geoms, 0] = self.friction
        self._last_fell = False
        self._push_left = 0
        self._episodes += 1
        self._last_x = 0.0
        mujoco.mj_resetData(self.model, self.data)
        n = self.reset_noise
        qpos = self.init_qpos + self.np_random.uniform(-n, n, self.model.nq)
        qvel = self.init_qvel + self.np_random.uniform(-n, n, self.model.nv)
        if self.gait_ref:
            self._phase = float(self.np_random.random())
            if self.np_random.random() < self.rsi:   # mitten im Gehen starten
                i = self.ref.index(self._phase)
                qpos[self._act_q] += self.ref.q[i]
                qpos[2] = self.ref.height[i] + 0.005
                qvel[self._act_v] += self.ref.qd[i]
                qvel[0] += self.ref.speed
        qpos[3:7] /= np.linalg.norm(qpos[3:7])  # Quaternion normiert halten
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)
        self._prev_action = np.zeros(self.model.nu)
        self._lift, self._lift_q = np.zeros(2), np.zeros(self.model.nu)
        self._air_time = np.zeros(2)
        self._feet_xy = self.data.xpos[self.foot_bodies, :2].copy()
        if self.w_clearance:  # Fusshöhe im Stand = Nullpunkt
            self._foot_rest = self.data.xpos[self.foot_bodies, 2] - self._ground_z(self._feet_xy)
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        com_before = self._com_xy()
        if self.push_force > 0:
            if self._push_left <= 0 and self.np_random.random() < self.dt / self.push_every:
                ang = self.np_random.uniform(0, 2 * np.pi)
                mag = self.np_random.uniform(0.5, 1.0) * self.push_force
                self._push_vec = np.array([np.cos(ang) * mag, np.sin(ang) * mag, 0.0])
                self._push_left = int(self.np_random.integers(5, 11))   # 0,1-0,2 s
            self.data.xfrc_applied[self.torso_id, :3] = self._push_vec if self._push_left > 0 else 0.0
            self._push_left -= 1
        if self.gait_ref:
            self._phase = (self._phase + self.dt / self.ref.cycle) % 1.0
            ref_i = self.ref.index(self._phase)
            ref_q, ref_v = self.ref.q[ref_i], self.ref.qd[ref_i]
            if self.gait_lift:
                lift_q = self._lift_reference()
                ref_q, ref_v = ref_q + lift_q, ref_v + (lift_q - self._lift_q) / self.dt
                self._lift_q = lift_q
            target = ref_q + self.action_scale * action
            effort = 0.0                                  # Motorkraft wie bisher: Summe (Moment / gear)^2
            for _ in range(self.frame_skip):
                torque = (self._kp * (target - self.data.qpos[self._act_q])
                          + self._kd * (ref_v - self.data.qvel[self._act_v]))
                self.data.ctrl[:] = np.clip(torque / self._gear, -1.0, 1.0)
                effort += float(np.sum(np.square(self.data.ctrl))) / self.frame_skip
                mujoco.mj_step(self.model, self.data)
        else:
            self.data.ctrl[:] = action
            effort = float(np.sum(np.square(action)))
            mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        com_after = self._com_xy()

        vel = (com_after - com_before) / self.dt
        height = self._torso_height()
        R = self.data.xmat[self.torso_id]
        up_z = R[8]                                  # z-Komponente der Torso-z-Achse (1 = aufrecht)
        tilt = np.arccos(np.clip(up_z, -1.0, 1.0))   # Neigung gegen die Senkrechte (rad)
        yaw = np.arctan2(R[3], R[0])                 # Blickrichtung des Torsos (0 = +x)
        healthy = self.min_height < height < self.max_height and up_z > self.min_up_z

        # Füsse
        contact = self._foot_contacts()
        feet_xy = self.data.xpos[self.foot_bodies, :2].copy()
        foot_speed2 = np.sum(np.square((feet_xy - self._feet_xy) / self.dt), axis=1)
        self._feet_xy = feet_xy
        self._air_time += self.dt
        landing = contact & (self._air_time > self.dt * 1.5)   # Fuss setzt nach Luftphase auf
        r_air = self.w_air * float(np.sum(np.clip(self._air_time - self.air_target, -0.1, 0.3) * landing))
        self._air_time[contact] = 0.0

        arm_dev = self.data.qpos[self._arm_idx] - self._arm_rest

        r_forward = self.w_forward * min(vel[0], self.v_target)
        c_overspeed = self.w_overspeed * max(0.0, vel[0] - self.v_target)
        r_healthy = self.w_healthy if healthy else 0.0
        r_upright = self.w_upright * float(np.exp(-(tilt / self.upright_sigma) ** 2))
        course = self._course()
        c_heading = self.w_heading * abs(yaw - course)
        c_angvel = self.w_angvel * float(np.sum(np.square(self.data.qvel[3:6])))
        c_ctrl = self.w_ctrl * effort
        c_smooth = self.w_smooth * float(np.sum(np.square(action - self._prev_action)))
        c_arm = self.w_arm * float(np.sum(self._arm_w * np.square(arm_dev)))
        c_flight = self.w_flight * float(not contact.any())
        c_slip = self.w_slip * float(np.sum(foot_speed2 * contact))
        c_lateral = self.w_lateral * abs(vel[1] - np.tan(course) * vel[0] if self.follow_line else vel[1])
        if self.follow_line:
            c_lateral += self.w_lateral * min(abs(self.data.qpos[1]), 2.0)   # Abstand von der Mittellinie
        knee = self.data.qpos[self._knee_idx]                      # rad, 0 = gestreckt, + = gebeugt
        knee_bend = np.clip(knee / self.knee_target, 0.0, 1.0)
        progress = float(np.clip(vel[0] / self.v_target, 0.0, 1.0))
        r_knee = self.w_knee * progress * float(np.sum(knee_bend * ~contact))
        r_clearance = 0.0
        if self.w_clearance:
            lift = self.data.xpos[self.foot_bodies, 2] - self._ground_z(feet_xy) - self._foot_rest
            clear = np.clip(lift / self.clearance_target, 0.0, 1.0)
            r_clearance = self.w_clearance * progress * float(np.sum(clear * ~contact))
        r_pose = r_jvel = r_phase = 0.0
        if self.gait_ref:
            dq = self.data.qpos[self._act_q] - ref_q
            dv = self.data.qvel[self._act_v] - ref_v
            r_pose = self.w_pose * float(np.exp(-2.0 * np.sum(self._pose_w * dq * dq)))
            r_jvel = self.w_jvel * float(np.exp(-0.02 * np.sum(self._pose_w * dv * dv)))
            r_phase = self.w_phase * float(np.mean(contact == self.ref.contact[ref_i]))
        self._prev_action = action.copy()

        shaping = (r_forward + r_upright + r_air + r_knee + r_clearance + r_pose + r_jvel + r_phase
                   - c_overspeed - c_heading - c_angvel - c_ctrl - c_smooth - c_arm - c_flight - c_slip - c_lateral)
        # Keine Begrenzung mehr (v2.0 hatte max(shaping, 0)): Die Summe war bei fast jedem Verhalten < 0,
        # wurde auf 0 gekappt, und damit war jeder Schritt genau w_healthy wert – egal ob er stand oder
        # ging. Ohne Unterschied im Reward lernte er nur Stehenbleiben. Stattdessen sind die Gewichte so
        # gewählt, dass auch zufälliges Zappeln pro Schritt noch > 0 bringt (Umfallen lohnt sich nicht).
        reward = r_healthy + shaping

        self._last_x = float(self.data.qpos[0])
        self._last_fell = not healthy
        info = {
            "x_position": self.data.qpos[0],
            "x_velocity": vel[0],
            "height": height,
            "z_position": self.data.qpos[2],
            "tilt_deg": float(np.degrees(tilt)),
            "foot_contact": contact.copy(),
            "shaping_raw": shaping,
            "r_forward": r_forward,
            "r_healthy": r_healthy,
            "r_upright": r_upright,
            "r_air": r_air,
            "r_knee": r_knee,
            "r_clearance": r_clearance,
            "r_pose": r_pose,
            "r_jvel": r_jvel,
            "r_phase": r_phase,
            "knee_deg": np.degrees(knee).copy(),
            "c_overspeed": c_overspeed,
            "c_heading": c_heading,
            "c_angvel": c_angvel,
            "c_ctrl": c_ctrl,
            "c_smooth": c_smooth,
            "c_arm": c_arm,
            "c_flight": c_flight,
            "c_slip": c_slip,
            "c_lateral": c_lateral,
        }
        if self._hfield_id >= 0:
            info["terrain_level"] = self.terrain_level
            info["episode_level"] = self._ep_level
            if self.drill_mix > 0:
                info["drill"] = self._ep_drill
        info["friction"] = self.friction
        return self._obs(), reward, not healthy, False, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self._height, self._width)
            self._hfield_dirty = False
        if self._hfield_dirty:  # neues Gelände auf die Grafikkarte laden
            mujoco.mjr_uploadHField(self.model, self._renderer._mjr_context, self._hfield_id)
            self._hfield_dirty = False
        self._renderer.update_scene(self.data, camera="track")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ---------------------------------------------------------------------- Reward-Varianten
import inspect as _inspect
import json as _json

# Alle Gewichte/Schwellen, die sich pro Lauf mit  train.py --reward k=v,k=v  ändern lassen
REWARD_DEFAULTS = {
    k: p.default for k, p in _inspect.signature(RoboWalkerEnv.__init__).parameters.items()
    if k.startswith("w_") or k in ("v_target", "upright_sigma", "air_target", "knee_target", "min_up_z", "min_height", "max_height",
                                     "height_scan", "friction_min", "friction_max", "push_force", "push_every",
                                     "level_mix", "curr_safe", "clearance_target", "drill_mix",
                                     "gait_ref", "gait_cycle", "action_scale", "gait_lift", "follow_line", "stair_mix", "rsi")
}


def parse_reward(text):
    """'w_arm=0.15,v_target=1.0' -> {'w_arm': 0.15, 'v_target': 1.0}; prüft die Namen."""
    out = {}
    for part in filter(None, (t.strip() for t in (text or "").split(","))):
        if "=" not in part:
            raise ValueError(f"'{part}': erwartet name=wert")
        k, v = (x.strip() for x in part.split("=", 1))
        if k not in REWARD_DEFAULTS:
            raise ValueError(f"Unbekanntes Reward-Gewicht '{k}'. Möglich: {', '.join(REWARD_DEFAULTS)}")
        out[k] = float(v)
    return out


def reward_from_run(run_dir):
    """Reward-Gewichte eines Laufs aus runs/<name>/config.json.

    Bevorzugt 'reward_weights' (ALLE Gewichte beim Start, unabhängig von späteren Änderungen der
    Standardwerte), sonst 'reward' (nur Abweichungen), sonst {} = aktuelle Standardwerte."""
    cfg = os.path.join(run_dir or "", "config.json")
    if not (run_dir and os.path.exists(cfg)):
        return {}
    c = _json.load(open(cfg))
    w = dict(c.get("reward_weights") or c.get("reward", {}))
    if w.get("rsi"):
        w["rsi"] = 0.0   # Tests und Videos starten immer im Stand
    return w


def reward_table(overrides):
    """Markdown-Tabelle aller wirksamen Gewichte; geänderte sind fett markiert."""
    rows = ["| Gewicht | Wert | Standard (v2.1) |", "|---|---|---|"]
    for k, d in REWARD_DEFAULTS.items():
        v = overrides.get(k, d)
        mark = "**" if k in overrides and overrides[k] != d else ""
        rows.append(f"| `{k}` | {mark}{v:g}{mark} | {d:g} |")
    return "\n".join(rows)


def load_vecnormalize(path):
    """Gespeicherte PPO-Normalisierung nur zum Anwenden laden (normalize_obs), ohne Umgebung.

    VecNormalize.load verlangt eine Umgebung mit gleich vielen Beobachtungswerten; mit Höhenkarte (75) oder
    Gangphase (53) passte die Standard-Umgebung (51) nicht."""
    import pickle
    with open(path, "rb") as f:
        vn = pickle.load(f)
    vn.training = vn.norm_reward = False
    return vn


def make_env(**kwargs):
    """Erstellt die Umgebung inkl. Zeitlimit (für Vektor-Envs und Subprozesse)."""
    return gym.wrappers.TimeLimit(RoboWalkerEnv(**kwargs), max_episode_steps=1000)


gym.register(
    id="RoboWalker-v0",
    entry_point=RoboWalkerEnv,
    max_episode_steps=1000,
)
