"""Whole brain before and after giving inhibition a floor (LIFParams.e_inh).

  .venv/bin/python -m experiment.inhibition_limit

Fixed before the first run: the limit is E_INH_MV = -63 mV, 11 mV below rest as
measured in MN5 (flybrain/neurons.py). -74 mV, the absolute MN5 value, is a
sensitivity check. The question is whether the walking command neurons (DNp09,
DNg100, DNg97) fire under resting senses with no added drive. The value is not
tuned towards that outcome.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("data/inhibition_limit.json")
CONDITIONS = {"no limit": None, "limit -63 mV": -63.0, "limit -74 mV": -74.0}
WALK = ("DNp09", "DNg100", "DNg97")
WATCH = ("DNa02", "MDN", "DNp01", "MN9", "GNG127", "AN05B007", "CL366", "VES104")
DRIVES_MV = (0, 40, 100, 200, 400)
SEEDS = (1, 2, 3)
SETTLE_MS, MEASURE_MS = 100, 200


def run_condition(name: str) -> dict:
    from experiment.walking_command_inhibition import RESTING
    from flybrain.loader import load_connectome
    from flybrain.network import MixedDynamicsNetwork
    from flybrain.neurons import E_INH_MV, LIFParams
    from organism.senses import IdentifiedSenses

    assert E_INH_MV == CONDITIONS["limit -63 mV"]
    e_inh = CONDITIONS[name]
    g = load_connectome(progress=False)
    types, senses = g.cell_type.astype(str), IdentifiedSenses.from_annotations(g.neuron_ids)
    cells = np.flatnonzero(np.isin(types, WALK))
    names = [f"{types[c]}_{g.side[c]}" for c in cells]
    walk = np.zeros((len(SEEDS), len(DRIVES_MV), len(cells)))
    rest = []
    for s, seed in enumerate(SEEDS):
        for d, drive in enumerate(DRIVES_MV):
            net = MixedDynamicsNetwork(g, LIFParams(dt=1.0, e_inh=e_inh), seed=seed)
            senses.apply(net, RESTING)
            if drive:
                net.add_drive(cells, float(drive))
            net.step(SETTLE_MS)
            counts, v_min, v_cells, exc, inh = np.zeros(g.n), np.inf, np.zeros(len(cells)), np.zeros(len(cells)), np.zeros(len(cells))
            to_mv = float(net.coupling) / float(net.one_minus_av)
            for _ in range(MEASURE_MS):
                counts += net.step(1)
                v_min = min(v_min, float(net.v.min()))
                v_cells += net.v[cells]
                exc += (net.g_spike + net.g_graded)[cells] * to_mv
                inh += (net.g_spike_inh + net.g_graded_inh)[cells] * to_mv
            hz = counts * 1000.0 / MEASURE_MS
            walk[s, d] = hz[cells]
            if drive == 0:
                spiking = hz[~net.is_graded]
                rest.append({
                    "mean_rate_hz": float(spiking.mean()), "fraction_active": float((spiking > 0).mean()),
                    "fraction_above_100hz": float((spiking > 100).mean()), "lowest_membrane_mV": v_min,
                    "cells_below_-75mV": float((net.v < -75).mean()),
                    "watched_hz": {t: float(hz[types == t].mean()) for t in WATCH},
                    "walk_membrane_mV": (v_cells / MEASURE_MS).tolist(),
                    "walk_excitation_mV": (exc / MEASURE_MS).tolist() if e_inh is not None else None,
                    "walk_inhibition_mV": (inh / MEASURE_MS).tolist() if e_inh is not None else ((exc + inh) / MEASURE_MS).tolist(),
                })

    def mean(key):
        vals = [r[key] for r in rest]
        if vals[0] is None:
            return None
        if isinstance(vals[0], dict):
            return {k: round(float(np.mean([v[k] for v in vals])), 1) for k in vals[0]}
        return np.round(np.mean(vals, axis=0), 4).tolist()

    return {"e_inh_mV": e_inh, "cells": names, "walk_hz_by_drive": walk.mean(0).round(1).tolist(),
            "walk_hz_seed_range": np.ptp(walk, axis=0).round(1).tolist(), "resting": {k: mean(k) for k in rest[0]}}


def main() -> dict:
    with ProcessPoolExecutor(len(CONDITIONS)) as pool:
        result = dict(zip(CONDITIONS, pool.map(run_condition, CONDITIONS)))
    OUT.write_text(json.dumps({"drives_mV": DRIVES_MV, "seeds": SEEDS, "settle_ms": SETTLE_MS, "measure_ms": MEASURE_MS, "conditions": result}, indent=1) + "\n")
    for name, r in result.items():
        print(f"\n== {name}")
        for d, hz in zip(DRIVES_MV, r["walk_hz_by_drive"]):
            print(f"  +{d:3d} mV", "  ".join(f"{c} {h:.0f}" for c, h in zip(r["cells"], hz)))
        for k, v in r["resting"].items():
            print(f"  {k}: {v}")
    return result


if __name__ == "__main__":
    main()
