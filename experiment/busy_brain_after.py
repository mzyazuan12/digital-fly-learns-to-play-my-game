"""Does the sugar reflex come back after the senses go quiet? (docs/busy_brain_protocol.md, follow-up)

  .venv/bin/python -m experiment.busy_brain_after
"""

import json

import numpy as np

from experiment.background_firing import _back, _keep
from experiment.busy_brain import OUT, SENSES
from flybrain.loader import load_connectome
from flybrain.network import MixedDynamicsNetwork
from flybrain.neurons import WSYN_MV, LIFParams
from organism.senses import IdentifiedSenses

BIN = 50


def one(g, senses, types, inner, kinds, seed: int) -> dict:
    net = MixedDynamicsNetwork(g, LIFParams(dt=1.0, contact_gain=WSYN_MV), seed=seed)
    net.intrinsic_noise_std = 0.0
    net.is_graded = np.zeros(net.n, dtype=bool)
    net.reset()
    net.v += np.float32(net.v_init_noise_std) * np.random.default_rng(seed).standard_normal(net.n).astype(np.float32)
    cells = np.concatenate([v for k, v in senses.groups.items() if k.split(".")[0] in kinds])
    sugar, mn9, rng = np.flatnonzero(np.isin(types, ("LB3b", "LB3c"))), types == "MN9", np.random.default_rng(1000 + seed)

    def run(ms, idx, hz):
        firing, total = [], np.zeros(net.n)
        for _ in range(ms // BIN):
            c = np.zeros(net.n)
            for _ in range(BIN):
                net.v[idx[rng.random(idx.size) < hz / 1000.0]] = net.v_th + 5.0
                c += net.step(1)
            firing.append(int((c[inner] > 0).sum()))
            total += c
        return firing, total * 1000.0 / ms

    bins = run(200, cells, 0)[0] + run(200, cells, 20)[0] + run(600, cells, 0)[0]
    kept, out = _keep(net), {"cells_per_50ms": bins}
    for name, hz in (("nothing", 0), ("sugar", 100)):
        _back(net, kept)
        first = run(100, sugar, hz)[0]
        firing, rate = run(300, sugar, hz)
        out[name] = {"MN9": round(float(rate[mn9].mean()), 2), "cells_per_50ms": first + firing}
    return out


def main() -> None:
    g = load_connectome(progress=False)
    senses, types = IdentifiedSenses.from_annotations(g.neuron_ids), g.cell_type.astype(str)
    inner = np.char.find(g.superclass.astype(str), "sensory") < 0
    out = {}
    for name, kinds in (("all senses", SENSES), ("light alone", ("sight",))):
        out[name] = {}
        for seed in range(1, 6):
            out[name][str(seed)] = r = one(g, senses, types, inner, kinds, seed)
            print(name, seed, r, flush=True)
    data = json.loads(OUT.read_text())
    data["after_post_hoc"] = out
    OUT.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
