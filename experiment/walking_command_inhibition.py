"""How far does resting-state inhibition hold the walking command neurons below threshold?

  .venv/bin/python -m experiment.walking_command_inhibition

The whole MaleCNS graph sits under resting sensory input. For each walking
command neuron (DNp09, DNg100, DNg97) this records the firing rate and the
steady membrane shift its summed synaptic current would cause, in mV from rest,
while the cells receive 0 to 400 mV of extra drive. Real chloride inhibition
stops near its reversal potential, some 10-20 mV below rest; this model's
current-based synapses have no such limit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from flybrain.kernels import edges_by_target
from flybrain.loader import load_connectome
from flybrain.network import LIFParams, MixedDynamicsNetwork
from organism.senses import HomeSensation, IdentifiedSenses

OUT = Path("data/walking_command_inhibition.json")
TYPES = ("DNp09", "DNg100", "DNg97")
DRIVES_MV = (0, 40, 100, 200, 400)
SEEDS = (1, 2, 3)
SETTLE_MS, MEASURE_MS = 100, 200
RESTING = HomeSensation(light=(0.6, 0.6), touch=(0.4,) * 6, stretch=(0.3,) * 6, smell=(0.4, 0.4))


def main() -> dict:
    g = load_connectome(progress=False)
    senses, types = IdentifiedSenses.from_annotations(g.neuron_ids), g.cell_type.astype(str)
    cells = np.flatnonzero(np.isin(types, TYPES))
    names = [f"{types[c]}_{g.side[c]}_{g.neuron_ids[c]}" for c in cells]
    ptr, order = edges_by_target(g.post, g.n)
    rate = np.zeros((len(SEEDS), len(DRIVES_MV), len(cells)))
    shift = np.zeros_like(rate)
    inhibitors: dict = {}
    for s, seed in enumerate(SEEDS):
        for d, drive in enumerate(DRIVES_MV):
            net = MixedDynamicsNetwork(g, LIFParams(dt=1.0), seed=seed)
            senses.apply(net, RESTING)
            if drive:
                net.add_drive(cells, float(drive))
            net.step(SETTLE_MS)
            spikes, g_sum = np.zeros(g.n), np.zeros(len(cells))
            for _ in range(MEASURE_MS):
                spikes += net.step(1)
                g_sum += net.g[cells]
            hz = spikes * 1000.0 / MEASURE_MS
            rate[s, d] = hz[cells]
            shift[s, d] = g_sum / MEASURE_MS * float(net.coupling) / float(net.one_minus_av)
            if seed == SEEDS[0] and drive == 0:
                graded = np.where(net.is_graded, net.graded_output, 0.0)
                for c, name in zip(cells, names):
                    e = order[ptr[c]:ptr[c + 1]]
                    pre = np.searchsorted(g.pre_ptr, e, side="right") - 1
                    current = net.weight[e] * (hz[pre] / 1000.0 / (1.0 - np.exp(-1.0 / 5.0)) + graded[pre])
                    inhibitors[name] = [{"type": str(types[pre[j]]), "body": int(g.neuron_ids[pre[j]]), "hz": round(float(hz[pre[j]]), 1)}
                                        for j in np.argsort(current)[:4]]
    result = {
        "drives_mV": DRIVES_MV, "seeds": SEEDS, "settle_ms": SETTLE_MS, "measure_ms": MEASURE_MS,
        "cells": {n: {"rate_hz": rate[:, :, i].mean(0).round(1).tolist(), "rate_hz_range_over_seeds": np.ptp(rate[:, :, i], axis=0).round(1).tolist(),
                      "synaptic_shift_mV": shift[:, :, i].mean(0).round(1).tolist(), "strongest_inhibitors_at_rest": inhibitors[n]}
                  for i, n in enumerate(names)},
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print("extra drive (mV):", *DRIVES_MV)
    for n, c in result["cells"].items():
        print(f"{n:22s} Hz {c['rate_hz']}  synaptic shift mV {c['synaptic_shift_mV']}  inhibited by", ", ".join(f"{i['type']} {i['hz']:.0f} Hz" for i in c["strongest_inhibitors_at_rest"][:3]))
    return result


if __name__ == "__main__":
    main()
