"""
Zufallsgelände für die Szene "terrain": bei JEDER Episode neu erzeugt, damit der Bot keine Strecke
auswendig lernen kann, sondern allgemein auf Gelände gehen lernt.

Das Gelände ist ein MuJoCo-Höhenfeld (heightfield) von x = -5 bis 45 m und y = -8 bis 8 m in 5-cm-Rastern.
Vor jeder Episode wird es mit dem Zufallsgenerator der Umgebung neu berechnet (gleicher Seed = gleiches
Gelände, wichtig für Tests und Rennen). Nach einem flachen Start (bis x = 2 m) folgen zufällig
aneinandergereihte Abschnitte:

    flat     eben, 1–3 m
    rough    Steine/Platten, bis 6 cm hoch
    slope    Rampe hoch oder runter, bis 15°
    stairs   3–8 Stufen hoch oder runter, bis 15 cm hoch, 30–45 cm tief
    bar      Querbalken, bis 12 cm hoch

Die Schwierigkeit `level` (0 = ganz flach, 1 = schwer) skaliert alle Höhen und Steigungen linear
(bei 1: Steine bis 6 cm, Rampen bis 15°, Stufen bis 15 cm, Balken bis 12 cm). Im Training steigt
sie automatisch, sobald der Bot weit genug kommt (Lehrplan / Curriculum, siehe RoboWalkerEnv).

Hindernis-Übung (`drill=True`, Runde 8): mehr Treppen und Balken (Anteile DRILL_P), und deren Höhe hängt nicht
vom Lehrplan ab, sondern von `obstacle_level` (in der Umgebung zufällig 0,35–0,9: Stufen ca. 3–13 cm, Balken
ca. 2–11 cm). Steine und Rampen bleiben auf `level`. Grund: Bei Lehrplan 0,3 sah der Bot nie Stufen über
4,5 cm, Treppe (8 cm) und Parcours (6 cm, Balken bis 10 cm) im Allrounder-Test aber schon.
"""

import numpy as np

X0, X1 = -5.0, 45.0          # Ausdehnung in x (m)
HALF_Y = 8.0                 # halbe Breite (m); breit genug, dass seitliches Abdriften nicht über den Rand führt
RES = 0.05                   # Rastergrösse (m)
NCOL = int(round((X1 - X0) / RES)) + 1
NROW = int(round(2 * HALF_Y / RES)) + 1
Z_RANGE = 1.0                # Höhen von -1 bis +1 m relativ zum Startboden
START_FLAT = 2.0             # flacher Start (m)

HFIELD_SIZE = [(X1 - X0) / 2, HALF_Y, 2 * Z_RANGE, 0.5]   # radius_x, radius_y, Höhe, Sockel
HFIELD_POS = [(X0 + X1) / 2, 0.0, -Z_RANGE]               # Höhenfeld-Wert 0.5 = Startboden z = 0

XS = np.linspace(X0, X1, NCOL)
YS = np.linspace(-HALF_Y, HALF_Y, NROW)


KINDS = ["flat", "rough", "slope", "stairs", "bar"]
NORMAL_P = [0.15, 0.25, 0.2, 0.3, 0.1]
DRILL_P = [0.15, 0.1, 0.1, 0.45, 0.2]


def generate(rng: np.random.Generator, level: float, drill: bool = False,
             obstacle_level: float | None = None) -> np.ndarray:
    """Höhen (m) als Array [NROW, NCOL]; 0 = Höhe des Startbodens."""
    d = float(np.clip(level, 0.0, 1.0))
    d_obst = d if obstacle_level is None else float(np.clip(obstacle_level, 0.0, 1.0))
    probs = DRILL_P if drill else NORMAL_P
    h = np.zeros((NROW, NCOL))
    x, base = START_FLAT, 0.0

    def cols(a, b):
        return (XS >= a) & (XS < b)

    while x < X1:
        kind = rng.choice(KINDS, p=probs)
        # hoch oder runter? Nicht aus dem Höhenbereich laufen
        up = rng.random() < (0.5 if abs(base) < 0.4 else (0.15 if base > 0 else 0.85))
        sign = 1.0 if up else -1.0
        if kind == "flat":
            length = rng.uniform(1.0, 3.0)
            h[:, cols(x, x + length)] = base
        elif kind == "rough":
            length = rng.uniform(2.0, 4.0)
            c = cols(x, x + length)
            h[:, c] = base
            amp = 0.06 * d
            cell = 0.25  # Steine ca. 25 cm gross
            nx, ny = int(np.ceil(length / cell)) + 1, int(np.ceil(2 * HALF_Y / cell)) + 1
            stones = rng.uniform(0, amp, (ny, nx)) * (rng.random((ny, nx)) < 0.6)
            ix = ((XS[c] - x) / cell).astype(int)
            iy = ((YS + HALF_Y) / cell).astype(int)
            h[:, c] += stones[iy][:, ix]
        elif kind == "slope":
            length = rng.uniform(2.0, 4.0)
            angle = np.radians(rng.uniform(0.5, 1.0) * 15 * d)
            if abs(base + sign * np.tan(angle) * length) > 0.8 * Z_RANGE:
                sign = -sign
            c = cols(x, x + length)
            h[:, c] = base + sign * np.tan(angle) * (XS[c] - x)
            base += sign * np.tan(angle) * length
        elif kind == "stairs":
            n = int(rng.integers(3, 9))
            step = rng.uniform(0.5, 1.0) * 0.15 * d_obst
            depth = rng.uniform(0.30, 0.45)
            if abs(base + sign * n * step) > 0.8 * Z_RANGE:
                sign = -sign
            for i in range(n):
                base += sign * step
                h[:, cols(x + i * depth, x + (i + 1) * depth)] = base
            length = n * depth
        else:  # bar
            width = rng.uniform(0.10, 0.20)
            bar_h = rng.uniform(0.5, 1.0) * 0.12 * d_obst
            h[:, cols(x, x + 1.0)] = base
            h[:, cols(x + 0.4, x + 0.4 + width)] = base + bar_h
            length = 1.0
        x += length
    return np.clip(h, -Z_RANGE, Z_RANGE)


def staircase(rng: np.random.Generator) -> np.ndarray:
    """Treppen-Übung (stair_mix): nach 1,5–2,5 m eine lange Treppe, 6–14 Stufen à 4–11 cm, 30–45 cm tief, zu 75 %
    hoch, sonst runter; danach eben."""
    step, depth = rng.uniform(0.04, 0.11), rng.uniform(0.30, 0.45)
    n = min(int(rng.integers(6, 15)), int(0.95 * Z_RANGE / step))
    sign = 1.0 if rng.random() < 0.75 else -1.0
    k = np.clip(np.floor((XS - rng.uniform(1.5, 2.5)) / depth) + 1, 0, n)
    return np.tile(sign * step * k, (NROW, 1))


def to_hfield(h: np.ndarray) -> np.ndarray:
    """Höhen (m) -> MuJoCo-Höhenfeld-Werte 0..1 (flach, Zeile = y, Spalte = x)."""
    return ((h + Z_RANGE) / (2 * Z_RANGE)).ravel()
