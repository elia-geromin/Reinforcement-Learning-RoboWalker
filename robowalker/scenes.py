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
    parcours  Hindernis-Parcours zum Testen (nicht zum Trainieren gedacht), ca. 45 m lang:
            Steine -> drei Querbalken (4/7/10 cm) -> Treppe hoch, Plateau, Treppe runter
            -> Rampe 8° -> Ziel-Plateau. Abschnitte: PARCOURS_SECTIONS
    terrain   Zufallsgelände (Höhenfeld), bei jeder Episode NEU erzeugt (terrain.py), mit
            Schwierigkeit 0..1 – zum Trainieren auf Gelände, ohne dass der Bot eine Strecke auswendig lernt

Alle Gelände-Geoms liegen in Gruppe TERRAIN_GROUP. Damit misst die Umgebung per Strahl die
Höhe des Torsos ÜBER DEM BODEN darunter (nicht über z = 0) – sonst würde z. B. auf der
Treppe das Umfallen falsch erkannt.
"""

import math

import mujoco
import numpy as np

SCENES = ("flat", "rough", "slope", "stairs", "ice", "parcours", "terrain")
HFIELD_NAME = "terrain"
TERRAIN_GROUP = 2  # Roboter: 0, Deko: 1 – Gruppe 2 ist im Viewer standardmässig sichtbar
_TERRAIN_RGBA = [0.45, 0.47, 0.52, 1]
_OBSTACLE_RGBA = [0.85, 0.45, 0.15, 1]  # Querbalken orange, damit man sie im Video sieht

# Parcours: (Start in m entlang x, Name). Wer z. B. x = 13 erreicht, ist auf der Treppe.
PARCOURS_SECTIONS = (
    (0.0, "Start"),
    (2.0, "Steine"),
    (6.8, "Balken"),
    (12.0, "Treppe hoch"),
    (15.2, "Plateau"),
    (17.2, "Treppe runter"),
    (22.0, "Rampe"),
    (26.95, "Ziel-Plateau"),
)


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


def _stones(world, x0, x1, n, h_max, seed, prefix):
    rng = np.random.default_rng(seed)  # immer gleiches Gelände
    for i in range(n):
        x, y = rng.uniform(x0, x1), rng.uniform(-1.5, 1.5)
        h = rng.uniform(0.01, h_max)
        sx, sy = rng.uniform(0.1, 0.35, size=2)
        _box(world, f"{prefix}_{i}", (x, y, h / 2), (sx, sy, h / 2), euler=(0, 0, rng.uniform(0, 180)))


def _stairs(world, start, n, height, depth, base, up, prefix):
    """n Stufen ab x=start; base = Höhe davor. up=False: Treppe nach unten bis auf base - n*height."""
    for i in range(n):
        top = base + ((i + 1) if up else (n - 1 - i)) * height
        if top > 0:
            _box(world, f"{prefix}_{i}", (start + (i + 0.5) * depth, 0, top / 2), (depth / 2, 2.0, top / 2))


def _ramp(world, start, length, angle_deg, name):
    angle, thick = math.radians(angle_deg), 0.1
    rise = length * math.sin(angle)
    # Platte so drehen, dass die Oberseite bei x = start auf Bodenhöhe beginnt
    cx = start + length / 2 * math.cos(angle) + thick / 2 * math.sin(angle)
    cz = rise / 2 - thick / 2 * math.cos(angle)
    _box(world, name, (cx, 0, cz), (length / 2, 2.0, thick / 2), euler=(0, -angle_deg, 0))
    return start + length * math.cos(angle), rise


def build_model(xml_path: str, scene: str = "flat") -> mujoco.MjModel:
    if scene not in SCENES:
        raise ValueError(f"Unbekannte Szene '{scene}'. Möglich: {', '.join(SCENES)}")
    spec = mujoco.MjSpec.from_file(xml_path)
    world = spec.worldbody
    floor = spec.geom("floor")
    floor.group = TERRAIN_GROUP

    if scene == "ice":
        floor.friction = [0.25, 0.05, 0.05]
        floor.priority = 1  # sonst nimmt MuJoCo die HÖHERE Reibung der beiden Geoms (Fuss 0.9) -> kein Eis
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

    elif scene == "parcours":
        _stones(world, 2.0, 6.0, 60, 0.04, seed=11, prefix="stone")
        for i, (x, h) in enumerate(((7.0, 0.04), (8.5, 0.07), (10.0, 0.10))):
            _box(world, f"bar_{i}", (x, 0, h / 2), (0.075, 2.0, h / 2), rgba=_OBSTACLE_RGBA)
        n, height, depth = 8, 0.06, 0.4
        _stairs(world, 12.0, n, height, depth, base=0.0, up=True, prefix="up")
        top = n * height
        _box(world, "mid_plateau", (16.2, 0, top / 2), (1.0, 2.0, top / 2))
        _stairs(world, 17.2, n, height, depth, base=0.0, up=False, prefix="down")
        end, rise = _ramp(world, 22.0, 5.0, 8, "ramp")
        _box(world, "goal_plateau", (end + 9, 0, rise / 2), (9, 2.0, rise / 2))

    elif scene == "terrain":
        import terrain
        hf = spec.add_hfield()
        hf.name = HFIELD_NAME
        hf.size = terrain.HFIELD_SIZE
        hf.nrow, hf.ncol = terrain.NROW, terrain.NCOL
        hf.userdata = [0.5] * (terrain.NROW * terrain.NCOL)  # Platzhalter, die Umgebung füllt es pro Episode
        g = world.add_geom()
        g.name = "terrain"
        g.type = mujoco.mjtGeom.mjGEOM_HFIELD
        g.hfieldname = HFIELD_NAME
        g.pos = terrain.HFIELD_POS
        g.group = TERRAIN_GROUP
        g.rgba = [0.42, 0.45, 0.50, 1]
        floor.pos = [0, 0, -terrain.Z_RANGE - 0.01]  # Boden unter das Gelände, sonst stünde er auf unsichtbarem Grund

    return spec.compile()
