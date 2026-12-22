"""Identified MaleCNS sensory neurons for a fly living in its home.

organism/channels.py splits sensory cells into coarse pools (every left head
sensory cell is "olfaction", every right one "gustation"; leg cells are shuffled
into "proprioception" and "contact"). Here each sense drives the cells the
official annotation labels for it:

  sight          R1-R6 photoreceptors, by eye (rootSide)
  smell          ORNs of glomeruli that respond to food odour, by antenna
  taste          gustatory cells of the leg that is standing in the food
  mouth          sugar cells of the labellum (LB3b, LB3c) while the mouth touches sugar
  touch          leg-bristle mechanoreceptors of the leg in contact
  joint stretch  chordotonal and hair-plate cells of each leg

MEASURED: which cells exist, their type, side and nerve.
ENGINEERED: every current amplitude, and brightness -> current.
ASSUMED: which taste cells respond to sugar. The annotation does not say, so
food drives all gustatory cells of the touching leg. That LB3b and LB3c sense sugar
is a prediction from the taste connectome (docs/mouth_taste_protocol.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flybrain.neurons import V_REST_MV, V_THRESHOLD_MV

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
LEGS = ("lf", "lm", "lh", "rf", "rm", "rh")
# Nerves by which each leg's sensory axons enter the cord.
LEG_NERVES = {
    "f": ("ProLN", "ProCN", "VProN", "DProN"),
    "m": ("MesoLN",),
    "h": ("MetaLN",),
}
# Food (vinegar / fruit) glomeruli: Semmelhack & Wang 2009 (DM1, VA2); Or22a (DM2) and Or59b (DM4) fruit esters.
FOOD_GLOMERULI = ("ORN_DM1", "ORN_VA2", "ORN_DM2", "ORN_DM4")
MOUTH_SUGAR = ("LB3b", "LB3c")

THRESHOLD_MV = V_THRESHOLD_MV - V_REST_MV


@dataclass(frozen=True)
class SenseGains:
    """Current at full stimulus, in mV of steady-state drive. ENGINEERED.

    Any stimulus above zero starts at the firing threshold (THRESHOLD_MV above rest), so weak
    light, odour or touch makes its receptors fire slowly rather than not at all.
    """

    sight: float = 14.0
    smell: float = 14.0
    taste: float = 14.0
    mouth: float = 36.0  # makes the sugar cells fire at about 100 Hz (docs/mouth_taste_protocol.md)
    touch: float = 10.0
    stretch: float = 10.0


@dataclass
class HomeSensation:
    """What the body's receptors pick up in one window. All values 0..1."""

    light: tuple[float, float] = (0.0, 0.0)
    smell: tuple[float, float] = (0.0, 0.0)
    taste: tuple[float, ...] = (0.0,) * 6  # per leg, order LEGS
    mouth: tuple[float, ...] = (0.0,)  # sugar on the mouth, which is on the midline
    touch: tuple[float, ...] = (0.0,) * 6
    stretch: tuple[float, ...] = (0.0,) * 6

    def as_dict(self) -> dict:
        return {k: [round(float(v), 3) for v in getattr(self, k)] for k in ("light", "smell", "taste", "mouth", "touch", "stretch")}


class IdentifiedSenses:
    def __init__(self, groups: dict[str, np.ndarray], gains: SenseGains | None = None):
        self.groups = groups
        self.gains = gains or SenseGains()

    @classmethod
    def from_annotations(cls, neuron_ids: np.ndarray, path: Path = ANNOTATIONS, gains: SenseGains | None = None) -> "IdentifiedSenses":
        import pandas as pd

        cols = ["bodyId", "type", "class", "subclass", "superclass", "rootSide", "entryNerve"]
        d = pd.read_feather(path, columns=cols)
        row_of = {int(b): i for i, b in enumerate(np.asarray(neuron_ids).tolist())}
        d = d[d["bodyId"].isin(row_of)]
        d = d.assign(row=[row_of[int(b)] for b in d["bodyId"]])

        def rows(mask) -> np.ndarray:
            return np.sort(d.loc[mask.fillna(False).to_numpy(bool), "row"].to_numpy(np.int32))

        side = {"l": d["rootSide"] == "L", "r": d["rootSide"] == "R"}
        g: dict[str, np.ndarray] = {}
        for s in "lr":
            g[f"sight.{s}"] = rows((d["type"] == "R1-R6") & side[s])
            g[f"smell.{s}"] = rows(d["type"].isin(FOOD_GLOMERULI) & side[s])
        g["mouth"] = rows(d["type"].isin(MOUTH_SUGAR))
        for leg in LEGS:
            here = d["entryNerve"].isin(LEG_NERVES[leg[1]]) & side[leg[0]]
            g[f"taste.{leg}"] = rows((d["class"] == "gustatory") & here)
            g[f"touch.{leg}"] = rows((d["class"] == "mechanosensory_tactile") & here)
            g[f"stretch.{leg}"] = rows(d["subclass"].isin(("chordotonal organ", "hair plate")) & here)
        return cls(g, gains)

    def counts(self) -> dict[str, int]:
        return {k: int(v.size) for k, v in self.groups.items()}

    def apply(self, net, s: HomeSensation) -> None:
        """Replace the network's drive with receptor currents. No other quantity enters the brain."""
        net.clear_drive()
        k = self.gains
        for i, eye in enumerate("lr"):
            self._add(net, f"sight.{eye}", k.sight, s.light[i])
            self._add(net, f"smell.{eye}", k.smell, s.smell[i])
        self._add(net, "mouth", k.mouth, s.mouth[0])
        for i, leg in enumerate(LEGS):
            self._add(net, f"taste.{leg}", k.taste, s.taste[i])
            self._add(net, f"touch.{leg}", k.touch, s.touch[i])
            self._add(net, f"stretch.{leg}", k.stretch, s.stretch[i])

    def _add(self, net, group: str, full: float, level: float) -> None:
        idx = self.groups.get(group)
        if idx is not None and idx.size and level > 0.0:
            net.add_drive(idx, float(THRESHOLD_MV + (full - THRESHOLD_MV) * level), source=f"sense.{group}")
