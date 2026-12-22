"""What keeps the resting brain firing? (docs/background_firing_protocol.md)

  .venv/bin/python -m experiment.background_firing diagnose   noise and graded cells, on and off
  .venv/bin/python -m experiment.background_firing where      which sense starts it, and which cells keep it going

Two parts of this model are not in the published one (Shiu et al. 2024): membrane noise in every
cell, and nerve-cord cells that release from the first millivolt above rest. `diagnose` runs all four
combinations through silence, resting senses, and silence again. It reports only how much of the
brain fires. The mouth and walking neurons are deliberately not reported.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("data/background_firing.json")
SEEDS = (1, 2, 3)
# membrane noise (mV), nerve-cord cells graded
VARIANTS = {"as in the home": (0.35, True), "no noise": (0.0, True), "all cells spike": (0.35, False), "published model": (0.0, False)}
BIN_MS, STAGES = 200, (("silence", 800), ("resting senses", 400), ("silence again", 600))


def brain(noise: float, graded: bool):
    from experiment.brain_tuning import Brain
    from flybrain.neurons import WSYN_MV

    b = Brain(WSYN_MV)
    b.net.intrinsic_noise_std = noise
    if not graded:
        b.net.is_graded = np.zeros(b.net.n, dtype=bool)
    return b


def diagnose_one(job) -> tuple[str, int, dict]:
    from experiment.walking_command_inhibition import RESTING
    from organism.senses import HomeSensation, IdentifiedSenses

    name, seed = job
    b = brain(*VARIANTS[name])
    net, senses, out = b.net, IdentifiedSenses.from_annotations(b.g.neuron_ids), {}
    sensory = np.char.find(b.g.superclass.astype(str), "sensory") >= 0
    cord = np.char.startswith(b.g.superclass.astype(str), "vnc")
    net.reset()
    net.rng = np.random.default_rng(seed)
    for stage, ms in STAGES:
        senses.apply(net, RESTING if stage == "resting senses" else HomeSensation())
        rows = []
        for _ in range(ms // BIN_MS):
            hz, release = np.zeros(net.n), 0.0
            for _ in range(BIN_MS // 20):
                hz += net.step(20) * 1000.0 / BIN_MS
                release += int((net.graded_output > 0.01).sum()) / (BIN_MS // 20)
            on = (hz > 0) & ~sensory
            rows.append({"brain cells firing": int((on & ~cord).sum()), "cord cells firing": int((on & cord).sum()), "graded cells releasing": round(release),
                         "mean Hz of firing cells": round(float(hz[on].mean()), 1) if on.any() else 0.0, "cells above 100 Hz": int((hz[on] > 100).sum())})
        out[stage] = rows
    return name, seed, out


HIDDEN = ("MN9", "DNp09", "DNg100", "DNg97")  # outcome cells, never printed here
SENSES = {"light": {"light": (0.6, 0.6)}, "smell": {"smell": (0.4, 0.4)}, "touch": {"touch": (0.4,) * 6}, "stretch": {"stretch": (0.3,) * 6},
          "feet on food": {"taste": (1.0,) * 6}, "sugar on mouth": {"mouth": (1.0,)}}


def where_one(job) -> tuple[str, dict]:
    """One sense for 300 ms, then silence. What is still firing 300-500 ms later, and does it need the optic lobes?"""
    from collections import Counter

    from organism.senses import HomeSensation, IdentifiedSenses

    name, cut = job
    b = brain(0.0, True)
    net, senses = b.net, IdentifiedSenses.from_annotations(b.g.neuron_ids)
    region = b.g.superclass.astype(str)
    if cut:
        net.lesion(np.flatnonzero(np.isin(region, cut)))
    net.reset()
    senses.apply(net, HomeSensation(**SENSES[name]))
    during = [int((net.step(100) > 0).sum()) for _ in range(3)]
    senses.apply(net, HomeSensation())
    net.step(300)
    hz = net.step(200) * 5.0
    on = hz > 0
    rate = Counter()
    for ty, h in zip(b.types[on], hz[on]):
        rate[ty] += float(h)
    out_drive = Counter()
    ptr, signs = b.g.pre_ptr, b.g.sign
    for c in np.flatnonzero(on):
        s = slice(int(ptr[c]), int(ptr[c + 1]))
        if s.stop > s.start:
            out_drive[b.types[c]] += float(hz[c] * (b.g.anatomical[s] * signs[s]).sum())
    return name + (" without " + "+".join(cut) if cut else ""), {
        "cells_during": during, "still_firing": int(on.sum()), "mean_hz": round(float(hz[on].mean()), 1) if on.any() else 0.0,
        "by_region": dict(Counter(region[on].tolist()).most_common(6)),
        "share_of_region": {k: round(float(on[region == k].mean()), 3) for k in ("ol_intrinsic", "visual_projection", "cb_intrinsic", "descending_neuron", "ascending_neuron")},
        "top_excitation": [k for k, v in out_drive.most_common(16) if k not in HIDDEN][:12]}


def main(step: str) -> None:
    data = json.loads(OUT.read_text()) if OUT.exists() else {"protocol": "docs/background_firing_protocol.md"}
    if step == "diagnose":
        jobs = [(v, s) for s in SEEDS[:2] for v in VARIANTS]
        with ProcessPoolExecutor(3) as pool:
            done = list(pool.map(diagnose_one, jobs))
        data["diagnose"] = {v: {str(s): r for n, s, r in done if n == v} for v in VARIANTS}
        for v, by_seed in data["diagnose"].items():
            for s, r in by_seed.items():
                print(v, "seed", s)
                for stage, rows in r.items():
                    print("   ", stage, [tuple(x.values()) for x in rows])
    elif step == "where":
        jobs = [(s, ()) for s in SENSES] + [("light", ("ol_intrinsic",)), ("smell", ("ol_intrinsic",)), ("touch", ("ol_intrinsic",))]
        with ProcessPoolExecutor(3) as pool:
            data["where"] = dict(pool.map(where_one, jobs))
        for k, v in data["where"].items():
            print(k)
            for a, x in v.items():
                print("   ", a, x)
    OUT.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
