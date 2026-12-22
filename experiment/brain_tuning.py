"""Tune the synaptic gain on the sugar reflex (docs/brain_tuning_protocol.md).

  .venv/bin/python -m experiment.brain_tuning tune              the W grid, r = 1
  .venv/bin/python -m experiment.brain_tuning refine            five values inside the bracket
  .venv/bin/python -m experiment.brain_tuning checks W          held-out checks H1-H3 at W
  .venv/bin/python -m experiment.brain_tuning walk W            the walking test: resting brain, then two newborns

Cells are driven as Poisson trains by lifting their membrane over threshold.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("data/brain_tuning.json")
W_GRID = (0.05, 0.07, 0.10, 0.14, 0.20, 0.275, 0.39, 0.55)
SUGAR_HZ = (0, 25, 50, 100, 150, 200)
SUGAR, WATER, BITTER = ("LB3b", "LB3c"), ("LB3a",), ("LB1a", "LB1b", "LB1c", "LB1d")
LOOMING, OTHER_VISUAL = ("LC4", "LPLC2"), ("LC10a",)
TUNE_SEEDS, CHECK_SEEDS = (1, 2), (1, 2, 3)
SETTLE_MS, MEASURE_MS = 100, 300
WORKERS = 2  # about 1 GB each


class Brain:
    def __init__(self, w: float, r: float = 1.0):
        from flybrain.loader import load_connectome
        from flybrain.network import MixedDynamicsNetwork
        from flybrain.neurons import E_INH_MV, LIFParams

        self.g = load_connectome(progress=False)
        self.types = self.g.cell_type.astype(str)
        self.net = MixedDynamicsNetwork(self.g, LIFParams(dt=1.0, e_inh=E_INH_MV, contact_gain=w), seed=0)
        if r != 1.0:
            self.net.functional_gain[self.g.sign < 0] = r
            self.net._rebuild_weights()

    def run(self, drive: dict, seed: int) -> dict:
        """drive: {(types...): Hz}. Returns mean rates (Hz) over the measuring window."""
        net = self.net
        net.reset()
        net.rng = np.random.default_rng(seed)
        net.v += np.float32(net.v_init_noise_std) * net.rng.standard_normal(net.n).astype(np.float32)
        poisson = np.random.default_rng(1000 + seed)
        cells = [(np.flatnonzero(np.isin(self.types, t)), hz / 1000.0) for t, hz in drive.items() if hz > 0]
        counts = np.zeros(net.n)
        for ms in range(SETTLE_MS + MEASURE_MS):
            for idx, p in cells:
                net.v[idx[poisson.random(idx.size) < p]] = net.v_th + 5.0
            c = net.step(1)
            if ms >= SETTLE_MS:
                counts += c
        hz = counts * 1000.0 / MEASURE_MS
        return {"hz": hz, "active": int((hz > 0).sum()), "driven": [round(float(hz[i].mean()), 1) for i, _ in cells]}

    def rate(self, hz: np.ndarray, *types: str) -> float:
        return float(hz[np.isin(self.types, types)].mean())


def tune_one(job) -> dict:
    w, r = job
    brain = Brain(w, r)
    mn9, active, driven = [], [], []
    for rate in SUGAR_HZ:
        runs = [brain.run({SUGAR: rate}, s) for s in TUNE_SEEDS]
        mn9.append(float(np.mean([brain.rate(x["hz"], "MN9") for x in runs])))
        active.append(int(np.mean([x["active"] for x in runs])))
        driven.append(runs[0]["driven"])
    peak = max(mn9)
    ratio = mn9[SUGAR_HZ.index(100)] / peak if peak > 0 else None
    return {"W": w, "r": r, "sugar_hz": SUGAR_HZ, "mn9_hz": [round(x, 1) for x in mn9], "cells_active": active, "sugar_cells_fired_hz": driven,
            "ratio_at_100hz": None if ratio is None else round(ratio, 3),
            "C1": bool(ratio is not None and 0.70 <= ratio <= 0.90 and peak >= 10.0), "C2": bool(mn9[0] < 1.0)}


def tune(jobs, key: str) -> list[dict]:
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(tune_one, jobs))
    save(key, rows)
    for x in rows:
        print(f"W {x['W']:.4f} r {x['r']:.2f}  MN9 {x['mn9_hz']} Hz  ratio {x['ratio_at_100hz']}  C1 {x['C1']} C2 {x['C2']}  active {x['cells_active']}", flush=True)
    return rows


def checks(w: float, r: float = 1.0) -> dict:
    brain, rows = Brain(w, r), []
    conditions = {"nothing": {}, "sugar": {SUGAR: 100}, "water": {WATER: 100}, "bitter": {BITTER: 100}, "sugar+bitter": {SUGAR: 100, BITTER: 100},
                  "looming": {LOOMING: 100}, "LC10a": {OTHER_VISUAL: 100}}
    out = {}
    for name, drive in conditions.items():
        runs = [brain.run(drive, s) for s in CHECK_SEEDS]
        out[name] = {t: [round(brain.rate(x["hz"], t), 1) for x in runs] for t in ("MN9", "DNp01", "DNp09", "DNg100", "DNg97")}
        out[name]["cells_active"] = [x["active"] for x in runs]
        print(f"{name:13s}", out[name], flush=True)
    m = {k: {t: float(np.mean(v[t])) for t in ("MN9", "DNp01")} for k, v in out.items()}
    verdict = {"H1": m["water"]["MN9"] > 1.0,
               "H2": m["bitter"]["MN9"] < 0.1 * m["sugar"]["MN9"] and m["sugar+bitter"]["MN9"] < m["sugar"]["MN9"],
               "H3": m["looming"]["DNp01"] > 1.0 and m["LC10a"]["DNp01"] < m["looming"]["DNp01"]}
    print(verdict)
    return {"W": w, "r": r, "seeds": CHECK_SEEDS, "conditions": out, "verdict": verdict}


def walk_brain(w: float) -> dict:
    from experiment.walking_command_inhibition import RESTING
    from organism.senses import IdentifiedSenses

    brain, out = Brain(w), []
    senses = IdentifiedSenses.from_annotations(brain.g.neuron_ids)
    for seed in CHECK_SEEDS:
        net = brain.net
        net.reset()
        net.rng = np.random.default_rng(seed)
        senses.apply(net, RESTING)
        net.step(SETTLE_MS)
        hz = net.step(MEASURE_MS) * 1000.0 / MEASURE_MS
        out.append({**{t: round(brain.rate(hz, t), 1) for t in ("DNp09", "DNg100", "DNg97", "DNa02", "MDN")}, "cells_active": int((hz > 0).sum())})
        print("resting brain, seed", seed, out[-1], flush=True)
    return {"W": w, "seeds": CHECK_SEEDS, "resting": out}


def walk_body(w: float) -> list[dict]:
    from experiment.home_inhibition_limit import SEEDS, live
    from flybrain.neurons import E_INH_MV

    with ProcessPoolExecutor(WORKERS, max_tasks_per_child=1) as pool:
        runs = list(pool.map(live, [(s, E_INH_MV, w) for s in SEEDS]))
    rows = [{"seed": s, "walks_by_itself": r["alone"]["path_mm"] >= 1.0, "phases": r} for s, r in zip(SEEDS, runs)]
    for row in rows:
        print("newborn", row["seed"], "walks by itself:", row["walks_by_itself"])
        for k, v in row["phases"].items():
            print(f"  {k:10s} {v['modes']} path {v['path_mm']} net {v['net_mm']} mm turned {v['turned_deg']} active {v['neurons_active']} {v['hz']}", flush=True)
    return rows


def load() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {"protocol": "docs/brain_tuning_protocol.md"}


def save(key: str, value) -> None:
    OUT.write_text(json.dumps({**load(), key: value}, indent=1) + "\n")


def bracket(rows: list[dict]) -> list[float]:
    """Five values between the neighbouring grid values whose ratios bracket 0.80 (log-spaced)."""
    usable = [x for x in rows if x["ratio_at_100hz"] is not None and max(x["mn9_hz"]) >= 10.0]
    for a, b in zip(usable, usable[1:]):
        if (a["ratio_at_100hz"] - 0.8) * (b["ratio_at_100hz"] - 0.8) < 0:
            return np.round(np.geomspace(a["W"], b["W"], 7)[1:-1], 4).tolist()
    return []


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "tune":
        tune([(w, 1.0) for w in W_GRID], "grid")
    elif step == "refine":
        values = bracket(load()["grid"])
        print("bracket", values)
        if values:
            tune([(w, 1.0) for w in values], "refined")
    elif step == "checks":
        w = float(sys.argv[2])
        save("checks_published_gain" if w == 0.275 else "checks", checks(w))  # 0.275: comparison only
    elif step == "walk":
        save("walk_brain", walk_brain(float(sys.argv[2])))
        save("walk_body", walk_body(float(sys.argv[2])))
