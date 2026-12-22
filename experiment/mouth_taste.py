"""Does sugar on the mouth reach the mouth's motor neuron in a living fly? (docs/mouth_taste_protocol.md)

  .venv/bin/python -m experiment.mouth_taste strength      current that makes the sugar cells fire at about 100 Hz
  .venv/bin/python -m experiment.mouth_taste brain         resting brain, no body
  .venv/bin/python -m experiment.mouth_taste body          two newborns in the home
  Add "published" to `strength` or `body` for the published synaptic gain, which the home uses again.
  .venv/bin/python -m experiment.mouth_taste why           post hoc: which sense of the living fly blocks the answer
  .venv/bin/python -m experiment.mouth_taste delay         post hoc: does it matter how long the brain has been running  .venv/bin/python -m experiment.mouth_taste recheck       post hoc: the tuning's checks, repeated in a brain that is already running
  .venv/bin/python -m experiment.mouth_taste quiet         post hoc: the same without the model's membrane noise, which starts the background firing
"""

from __future__ import annotations

import gc
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

TUNED_MV = 0.5194  # synaptic gain of docs/brain_tuning_protocol.md, in the home when the protocol was run
MOUTH_MV = {TUNED_MV: 48.0, 0.275: 36.0}  # chosen by `strength` for each synaptic gain
OUT = Path("data/mouth_taste.json")
STRENGTHS_MV = (10.0, 14.0, 18.0, 22.0, 26.0, 30.0, 36.0, 42.0, 48.0, 54.0, 60.0)  # the last five: amendment 1
TARGET_HZ = 100.0
SEEDS, NEWBORNS = (1, 2, 3), (11, 12)
SETTLE_MS, MEASURE_MS = 100, 300
PHASES = (("alone", 15), ("drop", 25), ("drop gone", 20), ("food under feet", 15))  # windows of 40 ms
FIRST = 5  # windows ignored after birth, and again after the drop is taken away


def _brain(w: float = TUNED_MV):
    from experiment.brain_tuning import Brain
    from organism.senses import IdentifiedSenses, SenseGains

    b = Brain(w)
    return b, IdentifiedSenses.from_annotations(b.g.neuron_ids, gains=SenseGains(mouth=MOUTH_MV[w]))


def _run(b, senses, sensation, seed: int) -> np.ndarray:
    b.net.reset()
    b.net.rng = np.random.default_rng(seed)
    senses.apply(b.net, sensation)
    b.net.step(SETTLE_MS)
    return b.net.step(MEASURE_MS) * 1000.0 / MEASURE_MS


def strength_one(seed: int, w: float) -> list[float]:
    from experiment.walking_command_inhibition import RESTING

    (b, senses), out = _brain(w), []
    for mv in STRENGTHS_MV:
        senses.gains = replace(senses.gains, mouth=mv)
        out.append(round(float(_run(b, senses, replace(RESTING, mouth=(1.0,)), seed)[senses.groups["mouth"]].mean()), 1))
    return out  # the mouth's motor neuron is deliberately not reported here


def brain_one(seed: int) -> dict:
    from experiment.walking_command_inhibition import RESTING

    (b, senses), out = _brain(), {}
    feet = {"taste": (1.0,) * 6}
    for name, extra in (("nothing", {}), ("sugar on mouth", {"mouth": (1.0,)}), ("food under feet", feet), ("both", {**feet, "mouth": (1.0,)})):
        hz = _run(b, senses, replace(RESTING, **extra), seed)
        out[name] = {"MN9": round(b.rate(hz, "MN9"), 1), "sugar cells": round(float(hz[senses.groups["mouth"]].mean()), 1), "cells_active": int((hz > 0).sum())}
    return out


def body_one(seed: int, w: float) -> dict:
    from organism.fly import VirtualFly
    from sim3d.home import WINDOW_TICKS, HomeRuntime

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / f"fly_{seed}"
        VirtualFly.birth(d.name, seed=seed, connectome="malecns", directory=d)
        gc.collect()  # the newborn's own copy of the graph
        rt = HomeRuntime(d, contact_gain=w)
        rt.senses.gains = replace(rt.senses.gains, mouth=MOUTH_MV[w])
        ends, rows, think = np.cumsum([n for _, n in PHASES]) + FIRST, [], rt.think

        def watched(obs, stimulate):
            """The home's own step, with a note of what was sensed and answered. Changes to the room apply from the next window."""
            cmd, neural = think(obs, stimulate)
            n, p = len(rows), rt.fly.body.pose
            rows.append({"phase": "waking" if n < FIRST else PHASES[min(int(np.searchsorted(ends, n, side="right")), len(PHASES) - 1)][0],
                         "mouth": obs.home.mouth[0], "feet": max(obs.home.taste), "xy": (p.x_mm, p.y_mm), "mode": cmd.mode, "eating": neural["eating"],
                         "sugar cells": float(rt.fly.net.counts[rt.senses.groups["mouth"]].mean()) * 1000.0 / WINDOW_TICKS, **neural["rates"]})
            if n + 1 in (ends[0], ends[1]):
                rt.act({"action": "sugar"})  # offer the drop, then take it away
            elif n + 1 == ends[2]:
                rt.world.move_food(p.x_mm, p.y_mm)
            elif n + 1 == ends[3]:
                rt.running = False
            return cmd, neural

        rt.think = watched
        rt.thread.start()
        rt.thread.join()
        if len(rows) != ends[-1]:
            raise RuntimeError(f"fly {seed} stopped after {len(rows)} windows")
    out = {}
    for name, _ in PHASES:
        r = [x for x in rows if x["phase"] == name][FIRST if name == "drop gone" else 0:]
        xy = np.array([x["xy"] for x in r])
        out[name] = {"windows": len(r), "mouth touching sugar": sum(x["mouth"] > 0 for x in r), "feet on food": sum(x["feet"] > 0 for x in r),
                     "eating": sum(x["eating"] for x in r), "path_mm": round(float(np.hypot(*np.diff(xy, axis=0).T).sum()), 2),
                     "MN9_per_window": [x["extend mouth"] for x in r],
                     "hz": {k: round(float(np.mean([x[k] for x in r])), 1) for k in ("extend mouth", "sugar cells", "walk", "back up", "escape")}}
    m = {k: v["hz"]["extend mouth"] for k, v in out.items()}
    return {"seed": seed, "pass": bool(m["drop"] > 1.0 and m["alone"] < 1.0 and m["drop gone"] < 1.0), "phases": out}


def why_one(seed: int) -> dict:
    """Sugar on the mouth of a standing newborn, with one of its other senses switched off at a time."""
    from experiment.walking_command_inhibition import RESTING
    from organism.fly import VirtualFly
    from sim3d.home import WINDOW_TICKS, HomeRuntime

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / f"fly_{seed}"
        VirtualFly.birth(d.name, seed=seed, connectome="malecns", directory=d)
        gc.collect()
        rt = HomeRuntime(d, contact_gain=TUNED_MV)
        rt.senses.gains = replace(rt.senses.gains, mouth=MOUTH_MV[TUNED_MV])
        for _ in range(4000):
            rt.fly.body.step_physics()
        obs = rt.sense()
        living, out = replace(obs.home, mouth=(1.0,)), {}
        off = {"light": (0.0, 0.0), "smell": (0.0, 0.0), "touch": (0.0,) * 6, "stretch": (0.0,) * 6}
        conditions = {"all senses": living, **{f"no {k}": replace(living, **{k: v}) for k, v in off.items()},
                      "mouth only": replace(living, **off), "senses of the brain-only test": replace(RESTING, mouth=(1.0,))}
        net, mn9 = rt.fly.net, rt.readout["extend mouth"]
        for name, sensation in conditions.items():
            net.reset()
            net.rng = np.random.default_rng(seed)
            obs.home, counts = sensation, []
            for _ in range(12):
                rt.think(obs, False)
                counts.append(float(net.counts[mn9].mean()) * 1000.0 / WINDOW_TICKS)
            out[name] = round(float(np.mean(counts[2:])), 1)
        return {"seed": seed, "living_senses": living.as_dict(), "MN9_hz": out}


DELAYS_MS, SUGAR_MS, BIN_MS = (0, 100, 200, 400, 800), 400, 100


def delay_one(seed: int) -> dict:
    """The brain runs for a while before the sugar comes. MN9 and activity in 100 ms bins.

    "as tuned" repeats the tuning's stimulus: sugar cells as 100 Hz Poisson trains, no other sense.
    """
    from experiment.walking_command_inhibition import RESTING

    (b, senses), out = _brain(), {}
    net, mn9, sugar = b.net, b.types == "MN9", senses.groups["mouth"]
    for kind in ("resting senses", "as tuned"):
        for delay in DELAYS_MS:
            net.reset()
            net.rng = np.random.default_rng(seed)
            poisson, hz, active = np.random.default_rng(1000 + seed), [], []
            if kind == "resting senses":
                senses.apply(net, RESTING)
            else:
                net.clear_drive()
            for ms in range(0, delay + SUGAR_MS, BIN_MS):
                if ms == delay and kind == "resting senses":
                    senses.apply(net, replace(RESTING, mouth=(1.0,)))
                counts = np.zeros(net.n)
                for _ in range(BIN_MS):
                    if ms >= delay and kind == "as tuned":
                        net.v[sugar[poisson.random(sugar.size) < 0.1]] = net.v_th + 5.0
                    counts += net.step(1)
                hz.append(round(float(counts[mn9].mean()) * 1000.0 / BIN_MS, 1))
                active.append(int((counts > 0).sum()))
            out[f"{kind}, sugar after {delay} ms"] = {"MN9_with_sugar_hz": round(float(np.mean(hz[-3:])), 1), "MN9_bins_hz": hz, "cells_active_bins": active}
    return out


RECHECK_DELAY_MS = 800


def recheck_one(seed: int, noise: bool = True) -> dict:
    """Stimuli of docs/brain_tuning_protocol.md (100 Hz Poisson, no other sense), after 800 ms of running."""
    from experiment.brain_tuning import LOOMING, SUGAR, WATER, Brain
    from flybrain.neurons import WSYN_MV

    out = {}
    for w in (WSYN_MV, TUNED_MV):
        b = Brain(w)
        if not noise:
            b.net.intrinsic_noise_std = 0.0
        for name, types, target in (("sugar", SUGAR, "MN9"), ("water", WATER, "MN9"), ("looming", LOOMING, "DNp01")):
            net, idx, poisson, counts = b.net, np.flatnonzero(np.isin(b.types, types)), np.random.default_rng(1000 + seed), np.zeros(b.net.n)
            net.reset()
            net.rng = np.random.default_rng(seed)
            net.step(RECHECK_DELAY_MS // 2)
            before = net.step(RECHECK_DELAY_MS // 2).copy()
            for ms in range(SETTLE_MS + MEASURE_MS):
                net.v[idx[poisson.random(idx.size) < 0.1]] = net.v_th + 5.0
                c = net.step(1)
                if ms >= SETTLE_MS:
                    counts += c
            out[f"{w} mV, {name}"] = {f"{target}_hz": round(b.rate(counts * 1000.0 / MEASURE_MS, target), 1),
                                      f"{target}_before_hz": round(b.rate(before * 2000.0 / RECHECK_DELAY_MS, target), 1),
                                      "cells_active_before": int((before > 0).sum())}
    return out


def main(step: str, gain: str = "tuned") -> None:
    from flybrain.neurons import WSYN_MV

    w, tag = (WSYN_MV, "_published_gain") if gain == "published" else (TUNED_MV, "")
    data = json.loads(OUT.read_text()) if OUT.exists() else {"protocol": "docs/mouth_taste_protocol.md"}
    if step == "strength":
        with ProcessPoolExecutor(3) as pool:
            table = np.array(list(pool.map(strength_one, SEEDS, [w] * len(SEEDS))))
        mean = table.mean(0)
        chosen = STRENGTHS_MV[int(np.abs(mean - TARGET_HZ).argmin())]
        data["strength" + tag] = {"mV": STRENGTHS_MV, "sugar_cells_hz": mean.round(1).tolist(), "by_seed": table.tolist(), "chosen_mV": chosen}
        print(data["strength" + tag])
    elif step == "brain":
        with ProcessPoolExecutor(3) as pool:
            data["brain"] = dict(zip(map(str, SEEDS), pool.map(brain_one, SEEDS)))
        for s, r in data["brain"].items():
            print("seed", s, r)
    elif step == "body":
        with ProcessPoolExecutor(2, max_tasks_per_child=1) as pool:  # about 1 GB each
            data["body" + tag] = list(pool.map(body_one, NEWBORNS, [w] * len(NEWBORNS)))
        for r in data["body" + tag]:
            print("newborn", r["seed"], "pass:", r["pass"])
            for k, v in r["phases"].items():
                print("  ", k, v)
    elif step == "why":
        with ProcessPoolExecutor(2, max_tasks_per_child=1) as pool:
            data["why_post_hoc"] = list(pool.map(why_one, NEWBORNS))
        for r in data["why_post_hoc"]:
            print(r)
    elif step == "delay":
        with ProcessPoolExecutor(3) as pool:
            data["delay_post_hoc"] = dict(zip(map(str, SEEDS), pool.map(delay_one, SEEDS)))
        for name in data["delay_post_hoc"]["1"]:
            print(name, [data["delay_post_hoc"][str(s)][name]["MN9_with_sugar_hz"] for s in SEEDS], data["delay_post_hoc"]["1"][name]["MN9_bins_hz"], data["delay_post_hoc"]["1"][name]["cells_active_bins"])
    elif step == "recheck":
        with ProcessPoolExecutor(3) as pool:
            data["recheck_post_hoc"] = dict(zip(map(str, SEEDS), pool.map(recheck_one, SEEDS)))
        for name in data["recheck_post_hoc"]["1"]:
            print(name, [data["recheck_post_hoc"][str(s)][name] for s in SEEDS])
    elif step == "quiet":
        with ProcessPoolExecutor(3) as pool:
            data["quiet_post_hoc"] = dict(zip(map(str, SEEDS), pool.map(recheck_one, SEEDS, [False] * len(SEEDS))))
        for name in data["quiet_post_hoc"]["1"]:
            print(name, [data["quiet_post_hoc"][str(s)][name] for s in SEEDS])
    OUT.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
