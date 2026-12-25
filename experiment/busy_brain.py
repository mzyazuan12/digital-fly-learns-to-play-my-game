"""Does the published sugar reflex survive a busy brain? (docs/busy_brain_protocol.md)

  .venv/bin/python -m experiment.busy_brain run          seeds 1-5, 1 ms steps
  .venv/bin/python -m experiment.busy_brain fine         seed 1 at 0.1 ms steps, two backgrounds

Finished seeds are kept, so an interrupted run carries on.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from experiment.background_firing import _back, _keep
from flybrain.loader import load_connectome
from flybrain.network import MixedDynamicsNetwork
from flybrain.neurons import WSYN_MV, LIFParams
from organism.senses import IdentifiedSenses

OUT = Path("data/busy_brain.json")
SENSES = ("sight", "smell", "touch", "stretch")
BACKGROUNDS = {"none": (SENSES, 0), "all 1 Hz": (SENSES, 1), "all 5 Hz": (SENSES, 5), "all 20 Hz": (SENSES, 20), **{f"{s} 20 Hz": ((s,), 20) for s in SENSES}}
BRANCHES = {"nothing": (), "sugar": ("LB3b", "LB3c"), "looming": ("LC4", "LPLC2")}
BEFORE_MS, SETTLE_MS, MEASURE_MS, STIM_HZ = 800, 100, 300, 100


def one(g, senses, types, name: str, seed: int, dt: float) -> dict:
    net = MixedDynamicsNetwork(g, LIFParams(dt=dt, contact_gain=WSYN_MV), seed=seed)
    net.intrinsic_noise_std = 0.0
    net.is_graded = np.zeros(net.n, dtype=bool)
    net.reset()
    net.v += np.float32(net.v_init_noise_std) * np.random.default_rng(seed).standard_normal(net.n).astype(np.float32)
    kinds, hz = BACKGROUNDS[name]
    cells = np.concatenate([v for k, v in senses.groups.items() if k.split(".")[0] in kinds])
    noise, per_ms, out = np.random.default_rng(1000 + seed), int(round(1 / dt)), {}

    def run(ms: int, extra, rng) -> np.ndarray:
        counts = np.zeros(net.n)
        for _ in range(ms * per_ms):
            net.v[cells[noise.random(cells.size) < hz * dt / 1000.0]] = net.v_th + 5.0
            net.v[extra[rng.random(extra.size) < STIM_HZ * dt / 1000.0]] = net.v_th + 5.0
            counts += net.step(1)
        return counts * 1000.0 / ms

    nobody = np.empty(0, dtype=np.int64)
    run(BEFORE_MS - 200, nobody, noise)
    before = run(200, nobody, noise)
    kept, state = _keep(net), noise.bit_generator.state
    for branch, driven in BRANCHES.items():
        _back(net, kept)
        noise.bit_generator.state = state  # the same background in every branch
        idx, rng = np.flatnonzero(np.isin(types, driven)), np.random.default_rng(2000 + seed)
        run(SETTLE_MS, idx, rng)
        rate = run(MEASURE_MS, idx, rng)
        out[branch] = {"MN9": round(float(rate[types == "MN9"].mean()), 2), "DNp01": round(float(rate[types == "DNp01"].mean()), 2),
                       "driven_hz": round(float(rate[idx].mean()), 1) if idx.size else None, "cells": int((rate > 0).sum())}
    return {"background_hz": round(float(before[cells].mean()), 1), "cells_before": int((before > 0).sum()), **out}


def main(step: str) -> None:
    data = json.loads(OUT.read_text()) if OUT.exists() else {"protocol": "docs/busy_brain_protocol.md"}
    g = load_connectome(progress=False)
    senses, types = IdentifiedSenses.from_annotations(g.neuron_ids), g.cell_type.astype(str)
    key, dt, seeds, names = ("fine", 0.1, (1,), ("none", "all 20 Hz")) if step == "fine" else ("run", 1.0, (1, 2, 3, 4, 5), tuple(BACKGROUNDS))
    for seed in seeds:
        done = data.setdefault(key, {}).setdefault(str(seed), {})
        for name in names:
            if name not in done:
                t = time.time()
                done[name] = one(g, senses, types, name, seed, dt)
                OUT.write_text(json.dumps(data, indent=1) + "\n")
                print(seed, name, f"{time.time() - t:.0f}s", done[name], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
