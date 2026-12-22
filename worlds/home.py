"""A fly-sized home: a glass terrarium with food, water, stones and a twig.

Unlike worlds/room.py, whose furniture exists only in the viewer, everything
here is part of the MuJoCo scene. The compound eyes render it, the legs collide
with it, and taste and smell come from where the fly's body actually is.
There is no task, no reward and no target.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from worlds.base import Solid, World

WIDTH, DEPTH, WALL = 90.0, 64.0, 14.0
SPAWN = (32.0, 30.0, 0.6)
FOOD_RADIUS = 6.0
SMELL_LENGTH_MM = 18.0  # e-folding distance of the food odour; ENGINEERED
STONES = (("stone_a", (71.0, 13.0), (7.5, 5.5, 4.2)), ("stone_b", (13.0, 13.0), (5.0, 4.0, 3.0)))
TWIG = ((16.0, 57.0, 1.0), (50.0, 51.0, 1.6), 0.9)


@dataclass
class Home(World):
    name: str = "home"
    width_mm: float = WIDTH
    depth_mm: float = DEPTH
    height_mm: float = WALL
    food_xy: tuple[float, float] = (56.0, 36.0)
    water_xy: tuple[float, float] = (24.0, 46.0)
    water_radius: float = 4.5
    daylight: float = 1.0
    _model: object = None

    # -------------------------------------------------------------- physics scene
    def add_to_physics(self, flygym_world, fly, segments) -> None:
        """Add the terrarium to the MuJoCo spec and let the given body segments collide with it."""
        import mujoco

        root = flygym_world.mjcf_root
        G = mujoco.mjtGeom
        solid = []

        def geom(name, kind, pos, size, rgba, collide=False, **kw):
            root.worldbody.add_geom(name=name, type=kind, pos=pos, size=size, rgba=rgba, contype=0, conaffinity=0, **kw)
            if collide:
                solid.append(name)

        glass = (0.62, 0.74, 0.70, 1.0)
        t, h = 0.6, WALL / 2
        geom("glass_w", G.mjGEOM_BOX, (-t, DEPTH / 2, h), (t, DEPTH / 2 + 2 * t, h), glass, True)
        geom("glass_e", G.mjGEOM_BOX, (WIDTH + t, DEPTH / 2, h), (t, DEPTH / 2 + 2 * t, h), glass, True)
        geom("glass_s", G.mjGEOM_BOX, (WIDTH / 2, -t, h), (WIDTH / 2, t, h), glass, True)
        geom("glass_n", G.mjGEOM_BOX, (WIDTH / 2, DEPTH + t, h), (WIDTH / 2, t, h), glass, True)
        geom("floor_tint", G.mjGEOM_BOX, (WIDTH / 2, DEPTH / 2, -0.009), (WIDTH / 2, DEPTH / 2, 0.01), (0.80, 0.66, 0.40, 1))
        for name, (x, y), r in STONES:
            geom(name, G.mjGEOM_ELLIPSOID, (x, y, 0.0), r, (0.30, 0.32, 0.30, 1), True)
        a, b, r = TWIG
        geom("twig", G.mjGEOM_CAPSULE, (0, 0, 0), (r, 0, 0), (0.30, 0.20, 0.11, 1), True, fromto=(*a, *b))
        geom("food", G.mjGEOM_CYLINDER, (*self.food_xy, 0.01), (FOOD_RADIUS, 0.02, 0), (0.86, 0.30, 0.16, 1))
        geom("water", G.mjGEOM_CYLINDER, (*self.water_xy, 0.01), (self.water_radius, 0.02, 0), (0.45, 0.62, 0.72, 1))
        for seg in segments:
            for g in fly.bodyseg_to_mjcfgeom[seg]:
                for other in solid:
                    root.add_pair(geomname1=g.name, geomname2=other, name=f"{g.name}-{other}")

    def bind(self, sim) -> None:
        """Keep a handle on the compiled model so the food can move while the fly lives here."""
        self._model = sim.mj_model
        self.move_food(*self.food_xy)

    def set_daylight(self, level: float) -> None:
        """Uniform illumination. The eyes' brightness is multiplied by it, which is exact for uniform light."""
        self.daylight = float(np.clip(level, 0.0, 1.0))

    def move_food(self, x: float, y: float) -> None:
        r = FOOD_RADIUS
        self.food_xy = (float(np.clip(x, r, WIDTH - r)), float(np.clip(y, r, DEPTH - r)))
        if self._model is not None:
            self._model.geom("food").pos[:2] = self.food_xy

    # -------------------------------------------------------------- receptors' surroundings
    def smell_at(self, x: float, y: float) -> float:
        d = max(0.0, float(np.hypot(x - self.food_xy[0], y - self.food_xy[1])) - FOOD_RADIUS)
        return float(np.exp(-d / SMELL_LENGTH_MM))

    def odor_at(self, x_mm: float, y_mm: float, z_mm: float = 0.5) -> float:
        return self.smell_at(x_mm, y_mm)

    def on_food(self, x: float, y: float, z: float) -> bool:
        return z < 0.6 and float(np.hypot(x - self.food_xy[0], y - self.food_xy[1])) <= FOOD_RADIUS

    def layout(self) -> dict:
        return {"width": WIDTH, "depth": DEPTH, "wall": WALL, "food": [*self.food_xy, FOOD_RADIUS],
                "water": [*self.water_xy, self.water_radius], "daylight": self.daylight,
                "stones": [{"xy": xy, "r": r} for _, xy, r in STONES], "twig": {"a": TWIG[0], "b": TWIG[1], "r": TWIG[2]}}


def home() -> Home:
    return Home(solids=[Solid(n, x - r[0], y - r[1], x + r[0], y + r[1], 0.0, r[2]) for n, (x, y), r in STONES],
                notes="Terrarium. Everything the viewer shows is in the physics scene. No task, no reward.")
