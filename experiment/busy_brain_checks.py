"""Two robustness checks on the busy brain result (docs/busy_brain_protocol.md).

  .venv/bin/python -m experiment.busy_brain_checks
"""

import json

import numpy as np

import experiment.busy_brain as bb
from flybrain.loader import load_connectome
from flybrain.network import MixedDynamicsNetwork
from flybrain.neurons import WSYN_MV, LIFParams
from organism.senses import IdentifiedSenses


def sugar_off(g, types, seed: int) -> dict:
    net = MixedDynamicsNetwork(g, LIFParams(dt=1.0, contact_gain=WSYN_MV), seed=seed)
    net.intrinsic_noise_std = 0.0
    net.is_graded = np.zeros(net.n, dtype=bool)
    net.reset()
    net.v += np.float32(net.v_init_noise_std) * np.random.default_rng(seed).standard_normal(net.n).astype(np.float32)
    sugar, rng, hz, cells = np.flatnonzero(np.isin(types, ("LB3b", "LB3c"))), np.random.default_rng(2000 + seed), [], []
    for ms in range(0, 1000, 100):
        c = np.zeros(net.n)
        for _ in range(100):
            if ms < 400:
                net.v[sugar[rng.random(sugar.size) < 0.1]] = net.v_th + 5.0
            c += net.step(1)
        hz.append(round(float(c[types == "MN9"].mean()) * 10, 1))
        cells.append(int((c > 0).sum()))
    return {"MN9_per_100ms": hz, "cells_per_100ms": cells}


class Strong(MixedDynamicsNetwork):
    def __init__(self, g, *a, **k):
        super().__init__(g, *a, **k)
        self.weight[g.anatomical < 5] = 0.0


def main() -> None:
    g = load_connectome(progress=False)
    senses, types = IdentifiedSenses.from_annotations(g.neuron_ids), g.cell_type.astype(str)
    off = {}
    for seed in range(1, 6):
        off[str(seed)] = sugar_off(g, types, seed)
        print("sugar off", seed, off[str(seed)], flush=True)
    bb.MixedDynamicsNetwork, strong = Strong, {}
    for seed in (1, 2, 3):
        strong[str(seed)] = {n: bb.one(g, senses, types, n, seed, 1.0) for n in ("none", "all 1 Hz", "all 20 Hz")}
        print("strong only", seed, {n: (r["cells_before"], r["nothing"]["MN9"], r["sugar"]["MN9"], r["sugar"]["cells"], r["looming"]["DNp01"]) for n, r in strong[str(seed)].items()}, flush=True)
    data = json.loads(bb.OUT.read_text())
    data["sugar_off_check"], data["strong_connections_check"] = off, strong
    bb.OUT.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
