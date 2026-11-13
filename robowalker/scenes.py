"""
Szenen für RoboWalker: gleicher Roboter (humanoid.xml), anderes Gelände.

Das Gelände wird beim Laden per MjSpec ergänzt – humanoid.xml bleibt unverändert und damit die
einzige Quelle der Roboter-Geometrie (auch für Blender). Da Beobachtung (51 Werte) und Aktionen
(20 Motoren) in allen Szenen gleich sind, lassen sich trainierte Gewichte direkt übertragen
und weitertrainieren (train.py --init-from).

    flat    ebener Boden (Standard, wie bisher)
    rough   flacher Boden mit verstreuten kleinen Platten (1–5 cm hoch)
    slope   nach 2 m eine Rampe mit 8° Steigung, danach ein Plateau
    stairs  nach 2 m Treppe: 12 Stufen à 8 cm hoch, 40 cm tief, danach ein Plateau
    ice     ebener, rutschiger Boden (Reibung 0.25 statt 0.9)

Alle Gelände-Geoms liegen in Gruppe TERRAIN_GROUP. Damit misst die Umgebung per Strahl die
Höhe des Torsos ÜBER DEM BODEN darunter (nicht über z = 0) – sonst würde z. B. auf der
Treppe das Umfallen falsch erkannt.
"""

import math

import mujoco
import numpy as np

SCENES = ("flat", "rough", "slope", "stairs", "ice")
TERRAIN_GROUP = 2  # Roboter: 0, Deko: 1 – Gruppe 2 ist im Viewer standardmässig sichtbar
_TERRAIN_RGBA = [0.45, 0.47, 0.52, 1]


def _box(body, name, center, half_size, euler=(0, 0, 0), rgba=_TERRAIN_RGBA):
    """euler in Grad (humanoid.xml verwendet angle=\"degree\")."""
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = list(half_size)
    g.pos = list(center)
    g.alt.type = mujoco.mjtOrientation.mjORIENTATION_EULER
    g.alt.euler = list(euler)
    g.group = TERRAIN_GROUP
    g.rgba = rgba
    g.material = ""
    return g


def build_model(xml_path: str, scene: str = "flat") -> mujoco.MjModel:
    if scene not in SCENES:
        raise ValueError(f"Unbekannte Szene '{scene}'. Möglich: {', '.join(SCENES)}")
    spec = mujoco.MjSpec.from_file(xml_path)
    world = spec.worldbody
    floor = spec.geom("floor")
    floor.group = TERRAIN_GROUP

    if scene == "ice":
        floor.friction = [0.25, 0.05, 0.05]
        floor.material = ""
        floor.rgba = [0.72, 0.85, 0.95, 1]  # hellblau, damit man Eis im Video erkennt

    elif scene == "rough":
        rng = np.random.default_rng(7)  # immer gleiches Gelände
        for i in range(250):
            x, y = rng.uniform(1.0, 20.0), rng.uniform(-1.5, 1.5)
            h = rng.uniform(0.01, 0.05)
            sx, sy = rng.uniform(0.1, 0.35, size=2)
            _box(world, f"stone_{i}", (x, y, h / 2), (sx, sy, h / 2), euler=(0, 0, rng.uniform(0, 180)))

    elif scene == "slope":
        angle, length, start = math.radians(8), 8.0, 2.0
        rise = length * math.sin(angle)
        thick = 0.1
        # Platte so drehen, dass die Oberseite bei x = start auf Bodenhöhe beginnt
        cx = start + length / 2 * math.cos(angle) + thick / 2 * math.sin(angle)
        cz = rise / 2 - thick / 2 * math.cos(angle)
        _box(world, "ramp", (cx, 0, cz), (length / 2, 1.5, thick / 2), euler=(0, -math.degrees(angle), 0))
        end = start + length * math.cos(angle)
        _box(world, "plateau", (end + 5, 0, rise / 2), (5, 1.5, rise / 2))

    elif scene == "stairs":
        n, height, depth, start = 12, 0.08, 0.4, 2.0
        for i in range(n):
            top = (i + 1) * height
            _box(world, f"step_{i}", (start + (i + 0.5) * depth, 0, top / 2), (depth / 2, 1.5, top / 2))
        end = start + n * depth
        _box(world, "plateau", (end + 5, 0, n * height / 2), (5, 1.5, n * height / 2))

    return spec.compile()
