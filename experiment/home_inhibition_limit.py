"""The living fly with and without the inhibition limit, left alone and then disturbed.

  .venv/bin/python -m experiment.home_inhibition_limit

Two copies of the same newborn (same seed) live in separate copies of the home.
Nothing commands them to walk. Phases, in the fly's own time: alone, food placed
8 mm ahead, touched, light off. Temporary individuals; the home's own fly is
not used.
"""

from __future__ import annotations

import gc
import json
import math
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("data/home_inhibition_limit.json")
SEEDS = (11, 12)
PHASES = (("alone", 40), ("food near", 25), ("touched", 15), ("light off", 15))  # windows of 40 ms
FIRST = 5  # windows ignored after waking: birth scatter and landing


def live(job) -> dict:
    seed, e_inh, *gain = job  # optional third entry: synaptic gain, mV per synapse
    from flybrain.neurons import WSYN_MV
    from organism.fly import VirtualFly
    from sim3d.home import HomeRuntime

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / f"fly_{seed}"
        VirtualFly.birth(d.name, seed=seed, connectome="malecns", directory=d)
        gc.collect()  # the newborn's own copy of the graph
        rt = HomeRuntime(d, e_inh=e_inh, contact_gain=gain[0] if gain else WSYN_MV)
        rt.thread.start()
        rows, seen = [], 0
        ends = np.cumsum([n for _, n in PHASES]) + FIRST
        phase = -1
        while seen < ends[-1] and rt.thread.is_alive():
            now = 0 if seen < FIRST else int(np.searchsorted(ends, seen, side="right"))
            p = rt.fly.body.pose
            if now != phase and now < len(PHASES):
                phase = now
                if PHASES[now][0] == "food near":
                    rt.act({"action": "food", "x": p.x_mm + 8 * math.cos(p.heading_rad), "y": p.y_mm + 8 * math.sin(p.heading_rad)})
                elif PHASES[now][0] == "light off":
                    rt.act({"action": "light", "level": 0.02})
            if phase >= 0 and PHASES[phase][0] == "touched":
                rt.touch_windows = 2
            if rt.window > seen:
                seen = rt.window
                if seen > FIRST:
                    rows.append({"phase": PHASES[phase][0], "mode": rt.command.mode if rt.command else "rest", "active": rt.neural["active"],
                                 "xy": (p.x_mm, p.y_mm), "heading": p.heading_rad, **{k: v for k, v in rt.neural["rates"].items()}})
            time.sleep(0.01)
        rt.stop()
        if len(rows) < sum(n for _, n in PHASES):
            raise RuntimeError(f"fly {seed}, limit {e_inh}: stopped after {len(rows)} windows")
    out = {}
    for name, _ in PHASES:
        r = [x for x in rows if x["phase"] == name]
        xy = np.array([x["xy"] for x in r])
        out[name] = {
            "windows": len(r), "modes": {m: sum(x["mode"] == m for x in r) for m in sorted({x["mode"] for x in r})},
            "path_mm": round(float(np.hypot(*np.diff(xy, axis=0).T).sum()), 2), "net_mm": round(float(np.hypot(*(xy[-1] - xy[0]))), 2),
            "turned_deg": round(math.degrees(r[-1]["heading"] - r[0]["heading"]), 1), "neurons_active": int(np.mean([x["active"] for x in r])),
            "hz": {k: round(float(np.mean([x[k] for x in r])), 1) for k in ("walk", "back up", "turn left", "turn right", "escape", "extend mouth")},
        }
    return out


def main() -> None:
    from flybrain.neurons import E_INH_MV

    # Two at a time: each fly needs about 1 GB, and four at once filled a 16 GB Mac.
    jobs = [(s, e) for s in SEEDS for e in (None, E_INH_MV)]
    with ProcessPoolExecutor(2, max_tasks_per_child=1) as pool:
        results = list(pool.map(live, jobs))
    OUT.write_text(json.dumps({"window_ms": 40, "phases": PHASES, "runs": [{"seed": s, "e_inh_mV": e, "phases": r} for (s, e), r in zip(jobs, results)]}, indent=1) + "\n")
    for (s, e), r in zip(jobs, results):
        print(f"\nseed {s}, limit {e}")
        for k, v in r.items():
            print(f"  {k:10s} {v['modes']} path {v['path_mm']} net {v['net_mm']} mm turned {v['turned_deg']} deg active {v['neurons_active']} {v['hz']}")


if __name__ == "__main__":
    main()
