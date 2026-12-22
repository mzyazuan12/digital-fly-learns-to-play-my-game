"""Amendment A11: how much did the macOS 27.3 update change the calibration stimulus?

The A9 stimulus array was not saved, only its SHA-256, so the size of the
change is measured on its effect: calibration runs of stage 2B-kappa (A8/A9
network, no stage 2M factors) are repeated with the regenerated stimulus and
compared with the motor-neuron maxima saved in A9's audit file. No stage 2M
network is simulated and no phase or coupling is computed.

  .venv/bin/python -m experiment.paper2_stage2M_stimulus_check
"""

from __future__ import annotations

import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiment import paper2_kappa_calibrate as kc

OUT = kc.ROOT / "data" / "paper2" / "stage2M_stimulus_check.json"
REPS = tuple(range(960, 968))
CASES = ((1.0, 0), (0.3, 1), (0.1, 0), (0.1, 2), (0.05, 0), (0.02, 3))  # (kappa, FACTORIAL index)


def _case(args):
    from experiment.paper2_cosim import Network
    from flybrain.pugliese_rate import RATE_MAX_HZ
    from flybrain.rate_stepper_batch import BatchRateStepper
    from organism.proprio_transduction import FACTORIAL

    kappa, ci = args
    cell = dict(FACTORIAL[ci])
    name = f"{cell['hair_plate_coxa']}-{cell['hair_plate_trochanter']}"
    a9 = json.loads(kc.OUT.read_text())["calibration"]
    path = kc.ROOT / a9["audit_file"]
    if kc.sha256(path) != a9["audit_sha256"]:
        raise RuntimeError("A9 audit file does not have the hash A9 recorded")
    z = np.load(path)
    where = {str(k): i for i, k in enumerate(z["keys"])}
    mn = z["mn_rows"]
    rows, I = kc.afferent_current_sequence(kc.stimulus_states(kc.T_S), cell)
    net = kc.kappa_network(Network.load(kc.SEED, kc.PARAM_BLOCK), kappa, kc.afferent_rows(), dn_off=True)
    r = list(REPS)
    st = BatchRateStepper(net.W, net.tau[r], net.gain[r], net.threshold[r], net.fr_cap[r], kc.H)
    buf, mx = np.zeros(net.W.shape[0]), np.zeros((len(mn), len(r)))
    for k in range(int(round(kc.T_S / kc.H))):
        buf[rows] = I[k]
        st.step(buf)
        if (k + 1) % kc.RECORD_EVERY == 0 and (k + 1) > kc.TRANSIENT_TICKS:
            np.maximum(mx, np.clip(st.R[mn], 0.0, RATE_MAX_HZ), out=mx)
    old = np.stack([z["values"][where[f"{kappa:g}|{name}|{i}"]] for i in r], axis=1)
    return {"kappa": kappa, "cell": name, "replicates": r, "n_values": int(old.size),
            "max_rate_hz": float(old.max()), "max_abs_difference_hz": float(np.abs(mx - old).max()),
            "active_label_changes": int(((mx > kc.ACTIVE_HZ) != (old > kc.ACTIVE_HZ)).sum())}


def stimulus_sha256() -> str:
    from organism.proprio_transduction import FACTORIAL

    states, h = kc.stimulus_states(kc.T_S), hashlib.sha256()
    for c in FACTORIAL:
        h.update(kc.afferent_current_sequence(states, dict(c))[1].tobytes())
    return h.hexdigest()


def main() -> int:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    with ProcessPoolExecutor(max_workers=6) as pool:
        cases = list(pool.map(_case, CASES))
    doc = {"what": __doc__.strip().splitlines()[0], "macos": platform.mac_ver()[0],
           "stimulus_sha256_now": stimulus_sha256(),
           "stimulus_sha256_A9": json.loads(kc.OUT.read_text())["calibration"]["stimulus_sha256"],
           "cases": cases, "max_abs_difference_hz": max(c["max_abs_difference_hz"] for c in cases),
           "active_label_changes": sum(c["active_label_changes"] for c in cases),
           "n_values": sum(c["n_values"] for c in cases)}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
