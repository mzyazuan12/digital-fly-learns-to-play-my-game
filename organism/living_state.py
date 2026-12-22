"""Everything about a fly that changes from moment to moment, in one small file.

VirtualFly.save writes the whole individual, synapses included (seconds). This
holds only the state that changes while it lives with learning off: membranes,
currents, spikes in flight, random generators, metabolism and command traces.
The file is written beside the old one and swapped in, so an interrupted save
leaves the previous state intact.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ARRAYS = ("v", "g", "g_spike", "g_graded", "drive", "refractory", "counts", "pre_trace", "post_trace",
          "last_spikes", "silent", "graded_output")
LATER_ARRAYS = ("g_spike_inh", "g_graded_inh")  # absent from states saved before the inhibitory reversal existed
SCALARS = ("cursor", "total_spikes", "sim_ms")
TRACES = ("walk_trace", "forward_trace", "steer_l_trace", "steer_r_trace", "reverse_trace")


def save_living_state(fly, path: Path, extra: dict | None = None) -> None:
    net, phys, path = fly.net, fly.physiology, Path(path)
    if np.any(net.plastic_component):
        raise RuntimeError("synapses have changed; use VirtualFly.save, which stores them")
    info = {
        "fly_id": fly.identity.fly_id, "n": int(net.n), "scalars": {k: float(getattr(net, k)) for k in SCALARS},
        "net_rng": net.rng.bit_generator.state, "phys_rng": phys.rng.bit_generator.state,
        "mod_rng": phys.neuromodulation.rng.bit_generator.state, "phys_seconds": float(phys.seconds),
        "physiology": phys.state.snapshot(), "neuromodulation": phys.neuromodulation.state.snapshot(),
        "traces": {k: float(getattr(fly.bridge, k)) for k in TRACES}, "extra": extra or {},
    }
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, info=np.array(json.dumps(info)), queue_len=np.array([len(q) for q in net.queue], np.int64),
                            queue=np.array([i for q in net.queue for i in q], np.int64),
                            **{k: getattr(net, k) for k in ARRAYS + LATER_ARRAYS})
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_living_state(fly, path: Path) -> dict:
    """Restore the state into an already loaded individual; returns the `extra` that was saved."""
    net, phys = fly.net, fly.physiology
    with np.load(path, allow_pickle=False) as z:
        info = json.loads(str(z["info"]))
        if info["fly_id"] != fly.identity.fly_id or info["n"] != net.n:
            raise ValueError(f"{path} belongs to another individual ({info['fly_id']}, {info['n']} neurons)")
        for k in ARRAYS:
            setattr(net, k, z[k].copy())
        for k in LATER_ARRAYS:
            setattr(net, k, z[k].copy() if k in z.files else np.zeros_like(net.g))
        ends = np.cumsum(z["queue_len"])
        net.queue = [part.tolist() for part in np.split(z["queue"], ends[:-1])]
    net.cursor, net.total_spikes = int(info["scalars"]["cursor"]), int(info["scalars"]["total_spikes"])
    net.sim_ms = info["scalars"]["sim_ms"]
    net.rng.bit_generator.state = info["net_rng"]
    phys.rng.bit_generator.state = info["phys_rng"]
    phys.neuromodulation.rng.bit_generator.state = info["mod_rng"]
    phys.seconds = info["phys_seconds"]
    phys.state.load(info["physiology"])
    phys.neuromodulation.state.load(info["neuromodulation"])
    for k, v in info["traces"].items():
        setattr(fly.bridge, k, v)
    return info["extra"]
