"""What keeps the walking command neurons inhibited: the senses, or the network itself?

  .venv/bin/python -m experiment.what_drives_stop_neurons

With inhibition limited at E_INH_MV, compares resting and full senses with no
senses at all, then removes the membrane noise or the graded (nonspiking) nerve
cord cells. Records the main inhibitors of the walking neurons and the
excitation and inhibition those neurons receive. Descriptive.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiment.walking_command_inhibition import RESTING
from flybrain.loader import load_connectome
from flybrain.network import MixedDynamicsNetwork
from flybrain.neurons import E_INH_MV, LIFParams
from organism.senses import HomeSensation, IdentifiedSenses

OUT = Path("data/what_drives_stop_neurons.json")
NOTHING = HomeSensation()
FULL = HomeSensation(light=(1.0, 1.0), smell=(1.0, 1.0), taste=(1.0,) * 6, touch=(1.0,) * 6, stretch=(1.0,) * 6)
# sensation, membrane noise and birth scatter, graded cells
CASES = {"resting": (RESTING, True, True), "full": (FULL, True, True), "none": (NOTHING, True, True),
         "none,no noise": (NOTHING, False, True), "none,no graded": (NOTHING, True, False), "rest,no graded": (RESTING, True, False)}
WALK, INHIBITORS = ("DNp09", "DNg100", "DNg97"), ("GNG127", "AN05B007", "CL366", "VES104", "LAL206")
SEEDS, SETTLE_MS, MEASURE_MS = (1, 2), 100, 200


def main() -> dict:
    g = load_connectome(progress=False)
    senses, types = IdentifiedSenses.from_annotations(g.neuron_ids), g.cell_type.astype(str)
    result = {}
    for name, (sensation, noise, graded) in CASES.items():
        rows = []
        for seed in SEEDS:
            net = MixedDynamicsNetwork(g, LIFParams(dt=1.0, e_inh=E_INH_MV), seed=seed)
            if not noise:
                net.intrinsic_noise_std = 0.0
                net.v.fill(net.v_rest)
            if not graded:
                net.lesion(np.flatnonzero(net.is_graded))
            senses.apply(net, sensation)
            net.step(SETTLE_MS)
            to_mv = float(net.coupling) / float(net.one_minus_av)
            counts, exc, inh = np.zeros(g.n), np.zeros(g.n), np.zeros(g.n)
            for _ in range(MEASURE_MS):
                counts += net.step(1)
                exc += net.g_spike + net.g_graded
                inh += net.g_spike_inh + net.g_graded_inh
            hz = counts * 1000 / MEASURE_MS
            of = lambda x, t, k=1.0: float(x[types == t].mean() * k)
            receptors = {f"{s} receptors Hz": float(np.mean([hz[v].mean() for k, v in senses.groups.items() if k.startswith(s)]))
                         for s in ("sight", "smell", "taste", "touch", "stretch")}
            rows.append({"spiking cells active": int((hz > 0).sum()), **receptors, **{f"{t} Hz": of(hz, t) for t in WALK + INHIBITORS},
                         **{f"{t} excitation mV": of(exc, t, to_mv / MEASURE_MS) for t in WALK},
                         **{f"{t} inhibition mV": of(inh, t, to_mv / MEASURE_MS) for t in WALK}})
        result[name] = {k: round(float(np.mean([r[k] for r in rows])), 1) for k in rows[0]}
    OUT.write_text(json.dumps({"e_inh_mV": E_INH_MV, "seeds": SEEDS, "cases": result}, indent=1) + "\n")
    keys = list(next(iter(result.values())))
    print(f"{'':22s}", *(f"{c:>15s}" for c in result))
    for k in keys:
        print(f"{k:22s}", *(f"{r[k]:15.1f}" for r in result.values()))
    return result


if __name__ == "__main__":
    main()
