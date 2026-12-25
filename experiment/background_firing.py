"""What keeps the resting brain firing? (docs/background_firing_protocol.md)

  .venv/bin/python -m experiment.background_firing diagnose   noise and graded cells, on and off
  .venv/bin/python -m experiment.background_firing where      which sense starts it, and which cells keep it going
  .venv/bin/python -m experiment.background_firing choose     the candidates of the protocol, in order
  .venv/bin/python -m experiment.background_firing refit      round 2: the strength of synapses that tire
  .venv/bin/python -m experiment.background_firing round3     two wiring facts: candidates E and F
  .venv/bin/python -m experiment.background_firing round3parts  after the decision: C, and each fact alone on top of it
  .venv/bin/python -m experiment.background_firing left       post hoc: which cells still fire after the senses end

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


MEASURED, FLYBRAIN = (0.77, 1006.0), (0.75, 50.0)  # strength left after a spike, recovery ms
CANDIDATES = {"A": {}, "B": {"depression": MEASURED}, "C": {"depression": FLYBRAIN, "sensory_tire": False},
              "D": {"depression": FLYBRAIN, "adaptation": (2.0, 100.0), "sensory_tire": False}}
# Round 3. P: sense cells fire at their far end. Q: no chemical excitation from antennal lobe local neurons onto projection neurons.
CANDIDATES |= {"E": {"P": True, "Q": True}, "F": {**CANDIDATES["C"], "P": True, "Q": True},
               "C with P": {**CANDIDATES["C"], "P": True}, "C with Q": {**CANDIDATES["C"], "Q": True}}
ROUND1, ROUND3, SEEDS3, FRESH3, BASELINE3_MS = ("A", "B", "C", "D"), ("E", "F"), (7, 8, 9), (10, 11, 12), 1000
GAINS_MV, FRESH = (0.39, 0.55, 0.78, 1.10, 1.56), (4, 5, 6)
BITTER, LOOMING, OTHER_VISUAL = ("LB1a", "LB1b", "LB1c", "LB1d"), ("LC4", "LPLC2"), ("LC10a",)


def candidate(name: str, gain: float | None = None):
    from organism.senses import IdentifiedSenses

    b = brain(0.0, True)
    if gain is not None:
        b.net.set_contact_gain(gain)
    apply_candidate(b.net, b.g, name)
    return b, IdentifiedSenses.from_annotations(b.g.neuron_ids)


def apply_candidate(net, g, name: str) -> None:
    c = CANDIDATES[name]
    net.intrinsic_noise_std = 0.0
    net.set_slow_transmitters(slow_cells(g))
    sensory = np.flatnonzero(np.char.find(g.superclass.astype(str), "sensory") >= 0)
    net.set_fatigue(c.get("depression"), c.get("adaptation"), rested=() if c.get("sensory_tire", True) else sensory)
    net.set_far_end(sensory if c.get("P") else ())
    if c.get("Q"):
        net.cut(chemical_lateral_excitation(g))


def chemical_lateral_excitation(g) -> np.ndarray:
    """Edges from excitatory antennal lobe local neurons (ALLN) onto projection neurons (ALPN)."""
    kind, post = g.cell_class.astype(str), g.post.astype(np.int64)
    out = [np.arange(g.pre_ptr[c], g.pre_ptr[c + 1]) for c in np.flatnonzero(kind == "ALLN")]
    edges = np.concatenate(out)
    return edges[(g.sign[edges] > 0) & (kind[post[edges]] == "ALPN")]


def slow_cells(g) -> np.ndarray:
    return np.flatnonzero(np.isin(g.neurotransmitter.astype(str), ("dopamine", "octopamine", "serotonin")) | np.char.startswith(g.cell_type.astype(str), "OA-"))


def _start(net, seed: int) -> np.random.Generator:
    net.reset()
    net.rng = np.random.default_rng(seed)
    net.v += np.float32(net.v_init_noise_std) * net.rng.standard_normal(net.n).astype(np.float32)
    return np.random.default_rng(1000 + seed)


def _keep(net) -> dict:
    return {**{k: v.copy() for k, v in vars(net).items() if isinstance(v, np.ndarray) and v.shape == (net.n,)}, "queue": [list(q) for q in net.queue], "cursor": net.cursor}


def _back(net, kept: dict) -> None:
    for k, v in kept.items():
        setattr(net, k, v.copy() if isinstance(v, np.ndarray) else [list(q) for q in v] if k == "queue" else v)


def settle(name: str, gain: float | None = None, seed: int = 1) -> dict:
    """S1 to S3."""
    from experiment.walking_command_inhibition import RESTING
    from organism.senses import HomeSensation

    b, senses = candidate(name, gain)
    net, out = b.net, {"slow transmitter cells": int(b.net.no_fast_output.size)}
    inner = np.char.find(b.g.superclass.astype(str), "sensory") < 0
    kenyon, dm1 = np.char.startswith(b.types, "KC"), b.types == "DM1_lPN"
    assert dm1.any()
    for what, sensation, ms in (("resting senses", RESTING, 800), ("food smell", HomeSensation(smell=(1.0, 1.0)), 300),
                                ("feet on food", HomeSensation(taste=(1.0,) * 6), 300), ("sugar on mouth", HomeSensation(mouth=(1.0,)), 300)):
        _start(net, seed)
        senses.apply(net, sensation)
        net.step(ms - 200)
        hz = net.step(200) * 5.0
        senses.apply(net, HomeSensation())
        net.step(300)
        after = net.step(200) * 5.0
        out[what] = {"cells": int((hz[inner] > 0).sum()), "above_100hz": round(float((hz[inner] > 100).mean()), 4), "kenyon_share": round(float((hz[kenyon] > 0).mean()), 3),
                     "DM1_projection_hz": round(float(hz[dm1].mean()), 1), "cells_after": int((after[inner] > 0).sum())}
    stimuli = [v for v in out.values() if isinstance(v, dict)]
    out["S1"] = all(v["cells_after"] < 500 for v in stimuli)
    out["S2"] = out["resting senses"]["above_100hz"] < 0.01 and out["resting senses"]["kenyon_share"] < 0.20
    out["S3"] = out["food smell"]["DM1_projection_hz"] > 5.0
    return out


def reflexes(job) -> dict:
    """S4 to S6 for one seed, each from the same brain after 800 ms of resting senses."""
    from dataclasses import replace

    from experiment.walking_command_inhibition import RESTING

    name, seed, gain, baseline_ms = job
    b, senses = candidate(name, gain)
    net, sugar, out = b.net, replace(RESTING, mouth=(1.0,)), {}
    _start(net, seed)
    senses.apply(net, RESTING)
    net.step(800)
    kept = _keep(net)
    for what, sensation, driven in (("nothing", RESTING, ()), ("sugar", sugar, ()), ("sugar and bitter", sugar, BITTER), ("looming", RESTING, LOOMING), ("LC10a", RESTING, OTHER_VISUAL)):
        _back(net, kept)
        senses.apply(net, sensation)
        idx, poisson, counts = np.flatnonzero(np.isin(b.types, driven)), np.random.default_rng(1000 + seed), np.zeros(net.n)
        assert idx.size or not driven
        measured = baseline_ms if what == "nothing" else 300
        for ms in range(100 + measured):
            net.v[idx[poisson.random(idx.size) < 0.1]] = net.v_th + 5.0
            c = net.step(1)
            if ms >= 100:
                counts += c
        hz = counts * 1000.0 / measured
        out[what] = {"MN9": round(b.rate(hz, "MN9"), 1), "DNp01": round(b.rate(hz, "DNp01"), 1), "sugar cells": round(float(hz[senses.groups["mouth"]].mean()), 1), "cells": int((hz > 0).sum())}
    return out


def left_one(name: str) -> tuple[str, dict]:
    """Post hoc: which cells still fire 300-500 ms after resting senses end."""
    from collections import Counter

    from experiment.walking_command_inhibition import RESTING
    from organism.senses import HomeSensation

    b, senses = candidate(name)
    net = b.net
    _start(net, 1)
    senses.apply(net, RESTING)
    net.step(800)
    senses.apply(net, HomeSensation())
    net.step(300)
    hz = net.step(200) * 5.0
    on = np.flatnonzero((hz > 0) & (np.char.find(b.g.superclass.astype(str), "sensory") < 0) & ~np.isin(b.types, HIDDEN))
    later = net.step(1000)
    total = Counter(b.types.tolist())
    return name, {"cells": int(on.size), "mean_hz": round(float(hz[on].mean()), 1), "still_firing_1_s_later": int((later[on] > 0).sum()),
                  "types": [f"{k} {v}/{total[k]}" for k, v in Counter(b.types[on].tolist()).most_common(24)]}


def choose(jobs, seeds=SEEDS, baseline_ms: int = 300, stop: bool = True) -> dict:
    """jobs: (candidate, gain). In order, until one passes."""
    result = {}
    with ProcessPoolExecutor(3) as pool:
        for base, gain in jobs:
            name = base if gain is None else f"{base} at {gain} mV"
            s = pool.submit(settle, base, gain, seeds[0])
            r = list(pool.map(reflexes, [(base, seed, gain, baseline_ms) for seed in seeds]))
            s, mean = s.result(), lambda what, cell: float(np.mean([x[what][cell] for x in r]))
            verdict = {"S1": s.pop("S1"), "S2": s.pop("S2"), "S3": s.pop("S3"),
                       "S4": all(x["sugar"]["MN9"] > 1.0 and x["nothing"]["MN9"] < 1.0 for x in r),
                       "S5": mean("sugar and bitter", "MN9") < mean("sugar", "MN9"),
                       "S6": mean("looming", "DNp01") > 1.0 and mean("LC10a", "DNp01") < mean("looming", "DNp01")}
            result[name] = {"settling": s, "reflexes": dict(zip(map(str, seeds), r)), "verdict": verdict, "pass": all(verdict.values())}
            print(name, "PASS" if result[name]["pass"] else "fail", verdict)
            for k, v in s.items():
                print("   ", k, v)
            for x in r:
                print("   ", x, flush=True)
            if result[name]["pass"] and stop:
                break
    return result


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
    elif step == "left":
        with ProcessPoolExecutor(3) as pool:
            data["left_post_hoc"] = dict(pool.map(left_one, ("A", "B", "C")))
        for k, v in data["left_post_hoc"].items():
            print(k, v)
    elif step == "choose":
        data["choose"] = choose([(c, None) for c in ROUND1])
    elif step == "round3":
        data["round3"] = choose([(c, None) for c in ROUND3], SEEDS3, BASELINE3_MS)
        passed = [c for c in ROUND3 if data["round3"].get(c, {}).get("pass")]
        if passed:
            print("\nconfirmation, fresh seeds")
            data["round3_confirm"] = choose([(passed[0], None)], FRESH3, BASELINE3_MS)
    elif step == "round3parts":
        data["round3_left_post_hoc"] = left_one("F")[1]
        print("F, still firing", data["round3_left_post_hoc"], flush=True)
        data["round3_parts_after_the_decision"] = choose([("C", None), ("C with P", None), ("C with Q", None)], SEEDS3, BASELINE3_MS, stop=False)
    elif step == "refit":
        data["refit"] = choose([("B", w) for w in GAINS_MV])
        passed = [w for w in GAINS_MV if data["refit"].get(f"B at {w} mV", {}).get("pass")]
        if passed:
            print("\nconfirmation, fresh seeds")
            data["confirm"] = choose([("B", passed[0])], FRESH)
    OUT.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
