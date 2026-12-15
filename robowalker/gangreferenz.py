"""
Menschlicher Gang als Referenzbewegung (für die Läufe ppo_mensch_*, Reward-Option gait_ref=1).

Grundlage: typische Gelenkwinkel-Kurven von Erwachsenen bei normalem Gehtempo, wie sie in Lehrbüchern der
Ganganalyse stehen (Verlauf nach Winter/Perry). Die Stützpunkte unten sind von Hand gerundete Richtwerte, keine
Messdaten einer Person. 0 % = Ferse des Beins setzt auf, ca. 62 % = Fuss hebt ab, 100 % = nächstes Aufsetzen.

    Hüfte  + = Beugung (Oberschenkel nach vorne)
    Knie   + = Beugung (kleine Welle beim Auftreten ca. 18°, im Schwung ca. 62°)
    Knöchel + = Fussspitze hoch, - = Abdrücken
    Arme schwingen gegengleich zum Bein derselben Seite, Ellbogen leicht gebeugt

Das rechte Bein läuft um einen halben Zyklus versetzt.
"""

import numpy as np

N = 200                # Stützstellen der Tabelle über einen Gangzyklus
STANCE = 0.62          # Anteil Standphase

HIP = [(0, 29), (10, 25), (20, 17), (30, 7), (40, -3), (50, -10), (55, -10), (62, -3), (70, 13), (80, 27), (88, 32), (95, 31)]
KNEE = [(0, 4), (6, 11), (14, 18), (25, 14), (38, 5), (48, 10), (55, 24), (62, 42), (72, 62), (80, 51), (90, 18), (96, 4)]
ANKLE = [(0, 0), (6, -5), (12, -2), (25, 5), (42, 10), (50, 6), (57, -9), (63, -17), (70, -9), (80, 0), (90, 1)]


def _curve(points, harmonics=7):
    """Periodische glatte Kurve durch die Stützpunkte (in Grad), als Tabelle mit N Werten."""
    x = np.array([p for p, _ in points] + [points[0][0] + 100]) / 100
    y = np.array([v for _, v in points] + [points[0][1]], dtype=float)
    f = np.fft.rfft(np.interp(np.arange(N) / N, x, y))
    f[harmonics + 1:] = 0
    return np.fft.irfft(f, N)


def joint_table():
    """{Gelenkname: Winkel in rad [N]} über einen Zyklus; Phase 0 = linke Ferse setzt auf."""
    half = N // 2
    ph = 2 * np.pi * np.arange(N) / N
    hip, knee, ankle = _curve(HIP), np.maximum(_curve(KNEE), 1.0), _curve(ANKLE)
    out = {}
    for side, shift in (("l", 0), ("r", half)):
        r = lambda a: np.roll(a, shift)
        out[f"hip_{side}_y"] = -r(hip)            # Modell: negativ = nach vorne
        out[f"knee_{side}"] = r(knee)
        out[f"ankle_{side}_y"] = -r(ankle)        # Modell: positiv = Fussspitze nach unten
        swing = r(np.cos(ph - 2 * np.pi * 0.0))   # +1 beim Aufsetzen der eigenen Ferse: Arm ist hinten
        out[f"shoulder_{side}_y"] = 2 + 18 * swing
        out[f"elbow_{side}"] = -(24 - 8 * swing)  # vorne stärker gebeugt als hinten
    # Schulter leicht abgespreizt, damit die Arme nicht am Becken streifen
    out["shoulder_l_x"], out["shoulder_r_x"] = np.full(N, 4.0), np.full(N, -4.0)
    # Becken dreht mit dem vorderen Bein mit (linkes Bein vorne -> Becken dreht nach rechts)
    out["abdomen_z"] = -4 * np.cos(ph)
    for j in ("abdomen_y", "hip_l_x", "hip_l_z", "hip_r_x", "hip_r_z", "ankle_l_x", "ankle_r_x"):
        out[j] = np.zeros(N)
    out["hip_l_z"], out["hip_r_z"] = 4 * np.cos(ph), 4 * np.cos(ph)  # Füsse zeigen trotz Beckendrehung geradeaus
    return {k: np.radians(v) for k, v in out.items()}


def contact_table():
    """Soll-Bodenkontakt [N, 2] (links, rechts): True = Standphase."""
    p = np.arange(N) / N
    return np.column_stack([p < STANCE, (p + 0.5) % 1 < STANCE])


class GaitReference:
    """Referenz passend zu einem MuJoCo-Modell: Winkel und Geschwindigkeiten in Aktuator-Reihenfolge."""

    def __init__(self, model, cycle=1.0):
        import mujoco
        self.cycle = cycle
        jid = model.actuator_trnid[:, 0]
        tab = joint_table()
        self.q = np.column_stack([tab[model.joint(j).name] for j in jid])
        self.qd = (np.roll(self.q, -1, 0) - np.roll(self.q, 1, 0)) / (2 * cycle / N)
        self.contact = contact_table()
        # Torso-Höhe pro Phase, damit der tiefere Fuss genau den Boden berührt, und Tempo aus der Standphase
        d = mujoco.MjData(model)
        adr = model.jnt_qposadr[jid]
        feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"foot_{s}") for s in "lr"]
        self.height, sole = np.zeros(N), np.zeros((N, 2, 4, 3))
        corners = np.array([(x, y, -1) for x in (-1, 1) for y in (-1, 1)], dtype=float)
        for i in range(N):
            d.qpos[:] = model.qpos0
            d.qpos[2] = 0.0
            d.qpos[adr] = self.q[i]
            mujoco.mj_kinematics(model, d)
            for k, g in enumerate(feet):
                sole[i, k] = d.geom_xpos[g] + (corners * model.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
            self.height[i] = -sole[i, :, :, 2].min()
        # Tempo: der tiefste Sohlenpunkt steht am Boden still, also bewegt sich der Torso genau umgekehrt
        v = []
        for i in range(N):
            k, c = np.unravel_index(sole[i, :, :, 2].argmin(), (2, 4))
            v.append(-(sole[(i + 1) % N, k, c, 0] - sole[i, k, c, 0]) / (cycle / N))
        self.speed = float(np.mean(v))
        self.sole = sole

    def index(self, phase):
        return int(phase * N) % N


if __name__ == "__main__":  # Referenz ansehen: python gangreferenz.py video.mp4
    import sys
    import imageio
    import mujoco
    from scenes import build_model
    m = build_model("humanoid.xml", "flat")
    g = GaitReference(m)
    print(f"Tempo aus der Kinematik {g.speed:.2f} m/s, Torso-Höhe {g.height.min():.3f}-{g.height.max():.3f} m")
    if len(sys.argv) > 1:
        d, r, frames = mujoco.MjData(m), mujoco.Renderer(m, 384, 512), []
        for f in range(150):
            i = g.index(f / 50 / g.cycle)
            d.qpos[0], d.qpos[2] = f / 50 * g.speed, g.height[i]
            d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]] = g.q[i]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera="track")
            frames.append(r.render())
        imageio.mimsave(sys.argv[1], frames, fps=50)
