"""Does sugar on the mouth reach the mouth's motor neuron in a living fly? (docs/mouth_taste_protocol.md)

  .venv/bin/python -m experiment.mouth_taste strength      current that makes the sugar cells fire at about 100 Hz
  .venv/bin/python -m experiment.mouth_taste brain         resting brain, no body
  .venv/bin/python -m experiment.mouth_taste body          two newborns in the home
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

OUT = Path("data/mouth_taste.json")
STRENGTHS_MV = (10.0, 14.0, 18.0, 22.0, 26.0, 30.0, 36.0, 42.0, 48.0, 54.0, 60.0)  # the last five: amendment 1
TARGET_HZ = 100.0
SEEDS, NEWBORNS = (1, 2, 3), (11, 12)
SETTLE_MS, MEASURE_MS = 100, 300
PHASES = (("alone", 15), ("drop", 25), ("drop gone", 20), ("food under feet", 15))  # windows of 40 ms
FIRST = 5  # windows ignored after birth, and again after the drop is taken away


def _brain():
    from experiment.brain_tuning import Brain
    from flybrain.neurons import WSYN_MALECNS_MV
    from organism.senses import IdentifiedSenses

    b = Brain(WSYN_MALECNS_MV)
    return b, IdentifiedSenses.from_annotations(b.g.neuron_ids)


def _run(b, senses, sensation, seed: int) -> np.ndarray:
    b.net.reset()
    b.net.rng = np.random.default_rng(seed)
    senses.apply(b.net, sensation)
    b.net.step(SETTLE_MS)
    return b.net.step(MEASURE_MS) * 1000.0 / MEASURE_MS


def strength_one(seed: int) -> list[float]:
    from experiment.walking_command_inhibition import RESTING

    (b, senses), out = _brain(), []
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


def body_one(seed: int) -> dict:
    from organism.fly import VirtualFly
    from sim3d.home import WINDOW_TICKS, HomeRuntime

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / f"fly_{seed}"
        VirtualFly.birth(d.name, seed=seed, connectome="malecns", directory=d)
        gc.collect()  # the newborn's own copy of the graph
        rt = HomeRuntime(d)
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


def main(step: str) -> None:
    data = json.loads(OUT.read_text()) if OUT.exists() else {"protocol": "docs/mouth_taste_protocol.md"}
    if step == "strength":
        with ProcessPoolExecutor(3) as pool:
            table = np.array(list(pool.map(strength_one, SEEDS)))
        mean = table.mean(0)
        chosen = STRENGTHS_MV[int(np.abs(mean - TARGET_HZ).argmin())]
        data["strength"] = {"mV": STRENGTHS_MV, "sugar_cells_hz": mean.round(1).tolist(), "by_seed": table.tolist(), "chosen_mV": chosen}
        print(data["strength"])
    elif step == "brain":
        with ProcessPoolExecutor(3) as pool:
            data["brain"] = dict(zip(map(str, SEEDS), pool.map(brain_one, SEEDS)))
        for s, r in data["brain"].items():
            print("seed", s, r)
    elif step == "body":
        with ProcessPoolExecutor(2, max_tasks_per_child=1) as pool:  # about 1 GB each
            data["body"] = list(pool.map(body_one, NEWBORNS))
        for r in data["body"]:
            print("newborn", r["seed"], "pass:", r["pass"])
            for k, v in r["phases"].items():
                print("  ", k, v)
    OUT.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
