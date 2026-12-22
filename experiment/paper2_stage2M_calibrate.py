"""Stage 2M (amendment A10): fix kappa*_2M by the A8 criteria with the equal-current factors.

Set-up and grid are exactly A8's (experiment.paper2_kappa_calibrate, imported
and unmodified): calibration replicates 960-1023, DN drive off, no body, the
walking-clip stimulus (its SHA-256 must equal A9's, or A11's after the macOS
27.3 update), r* = 100 Hz, the 4
hair-plate cells and the 12-value kappa grid. The only change is the network:
experiment.paper2_stage2M_mechanism.stage2M_network with the factor table
data/paper2/stage2M_factor_table.json (verified against a fresh build).

Recorded (A10):
- C1, C2 and "both" fractions per (kappa, cell), A8's pass rule and kappa*_2M
  (largest grid kappa passing in all 4 cells), via kc.summarise;
- the A8 effectiveness label at kappa*_2M;
- per cell, the order index O_c: kappa_rec,j = smallest grid kappa at which MN j
  is active (> 1 Hz after 250 ms) in >= 50% of replicates; O_c = Spearman
  (size_j, kappa_rec,j) over MNs recruited on the grid. "size-ordered" iff
  O_c > 0 in all 4 cells, each with >= 10 recruited MNs. The number of MNs
  whose active fraction is not monotone in kappa is reported;
- the gate: status "ready" iff kappa*_2M exists, the label is "effective" or
  "mixed", and the recruitment is size-ordered. Otherwise the confirmatory arm
  is refused and the calibration is the stage's result.
- for reference, O_c of the A8 (A9) calibration from its audit file, if present
  with the hash A9 recorded.

Nothing here computes a phase, lag, coherence or coordination read-out (AST
test). Refuses to overwrite.

  .venv/bin/python -m experiment.paper2_stage2M_calibrate --workers 9
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiment import paper2_kappa_calibrate as kc
from experiment import paper2_stage2M_mechanism as mech

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "paper2" / "stage2M_frozen.json"
AUDIT_DIR = ROOT / "outputs"
A9_PATH = ROOT / "data" / "paper2" / "stage2Bk_kappa_frozen.json"
A9_SHA256 = "0e59ac6b5be3f729b7e3560aa13395bb27311d42ac7dc93fac5be8bc92e0160a"  # amendment A9
A9_STIMULUS_SHA256 = "c6ede5aa3cc305d4847cd0fd9330fbe772493507237a78d3ac29afc1ac1b6562"
# Regenerated after the macOS 27.3 update of 19 December 2026; same code, data and package versions.
# Accepted by amendment A11 on the evidence in data/paper2/stage2M_stimulus_check.json.
A11_STIMULUS_SHA256 = "53af2ed3b4a96e21cbdc398b02476eba635a398e82a3f838811a5ab7d34838b5"
RECRUIT_FRACTION = 0.5
BATCH = 16  # replicates integrated together; numerically the same as one at a time
MIN_RECRUITED = 10
READY_LABELS = ("effective", "mixed")
CODE_FILES = (
    "flybrain/rate_stepper.py", "flybrain/rate_stepper_batch.py", "organism/proprio_transduction.py", "organism/flybody_tethered.py",
    "experiment/paper2_cosim.py", "experiment/paper2_kappa_calibrate.py", "experiment/paper2_kappa_run.py",
    "experiment/paper2_stage2B_run.py", "experiment/paper2_stage2M_mechanism.py", "experiment/paper2_stage2M_calibrate.py",
)

_W: dict = {}


def cell_key(c: dict) -> str:
    return f"{c['hair_plate_coxa']}-{c['hair_plate_trochanter']}"


# ----------------------------------------------------------------------------- order index and gate
def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    rx, ry = rankdata(x), rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def order_index(active_fraction: dict, sizes: np.ndarray, kappas) -> dict:
    """active_fraction: kappa -> (n_mn,) fraction of replicates in which each MN is active (one cell)."""
    ks = sorted(float(k) for k in kappas)  # ascending: the first crossing is the smallest kappa
    n = len(sizes)
    k_rec = np.full(n, np.nan)
    for k in ks:
        new = (np.asarray(active_fraction[k]) >= RECRUIT_FRACTION) & np.isnan(k_rec)
        k_rec[new] = k
    rec = ~np.isnan(k_rec)
    non_monotone = 0
    for j in range(n):
        fr = [active_fraction[k][j] >= RECRUIT_FRACTION for k in ks]
        if any(fr[a] and not fr[b] for a in range(len(ks)) for b in range(a + 1, len(ks))):
            non_monotone += 1
    O = _spearman(np.asarray(sizes)[rec], k_rec[rec]) if rec.sum() >= 3 else float("nan")
    return {"O": None if not np.isfinite(O) else O, "n_recruited": int(rec.sum()), "n_mn": int(n),
            "n_non_monotone": int(non_monotone), "kappa_rec": [None if np.isnan(v) else float(v) for v in k_rec],
            "valid": bool(rec.sum() >= MIN_RECRUITED and np.isfinite(O))}


def order_indices_from_audit(keys, values, mn_rows, sizes_by_row, kappas, cells) -> dict:
    """keys 'kappa|cell|replicate' -> per-MN max rate after 250 ms; returns order_index per cell."""
    keys = [str(k) for k in keys]
    sizes = np.array([sizes_by_row[int(r)] for r in mn_rows], dtype=np.float64)
    out = {}
    for c in cells:
        af = {}
        for k in kappas:
            sel = [i for i, key in enumerate(keys) if float(key.split("|")[0]) == float(k) and key.split("|")[1] == c]
            if not sel:
                raise RuntimeError(f"no runs for kappa {k}, cell {c}")
            af[float(k)] = (np.asarray(values)[sel] > kc.ACTIVE_HZ).mean(axis=0)
        out[c] = order_index(af, sizes, kappas)
    return out


def size_ordered(orders: dict) -> bool:
    return all(o["valid"] and o["O"] is not None and o["O"] > 0 for o in orders.values())


def gate(kappa_star, label: str, ordered: bool) -> dict:
    reasons = []
    if kappa_star is None:
        reasons.append("no grid kappa meets C1 and C2 in all 4 cells")
    elif label not in READY_LABELS:
        reasons.append(f"effectiveness label at kappa*_2M is {label!r}")
    if not ordered:
        reasons.append("recruitment is not size-ordered (O_c > 0 with >= 10 recruited MNs in all 4 cells)")
    return {"status": "ready" if not reasons else "not_ready", "confirmatory_test": not reasons, "reasons": reasons}


# ----------------------------------------------------------------------------- worker
def _init(seqs, mn_rows, T, f):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    _W["seqs"], _W["mn_rows"], _W["T"], _W["f"] = seqs, mn_rows, T, f


def _job(args):
    """One batch of replicates at one (kappa, cell). Bit-identical to one RateStepper run per replicate."""
    reps, kappa, ck = args
    rows, I = _W["seqs"][ck]
    mn_rows, T = _W["mn_rows"], _W["T"]
    from experiment.paper2_cosim import Network
    from flybrain.pugliese_rate import RATE_MAX_HZ
    from flybrain.rate_stepper_batch import BatchRateStepper

    t0 = time.time()
    try:
        if "base" not in _W:
            _W["base"] = Network.load(kc.SEED, kc.PARAM_BLOCK)
            _W["nets"] = {}
        if kappa not in _W["nets"]:
            _W["nets"][kappa] = mech.stage2M_network(_W["base"], kappa, _W["f"], kc.afferent_rows(), dn_off=True)
        net = _W["nets"][kappa]
        if np.any(net.dn_input):
            raise RuntimeError("calibration needs the DN drive off")
        r = list(reps)
        st = BatchRateStepper(net.W, net.tau[r], net.gain[r], net.threshold[r], net.fr_cap[r], kc.H)
        n = int(round(T / kc.H))
        Ibuf = np.zeros(net.W.shape[0])
        mx = np.zeros((len(mn_rows), len(r)))
        for k in range(n):
            Ibuf[rows] = I[k]
            st.step(Ibuf)
            if (k + 1) % kc.RECORD_EVERY == 0 and (k + 1) > kc.TRANSIENT_TICKS:
                np.maximum(mx, np.clip(st.R[mn_rows], 0.0, RATE_MAX_HZ), out=mx)
        finite = np.all(np.isfinite(st.R), axis=0)
        sec = round((time.time() - t0) / len(r), 2)
        return [{"replicate": rep, "kappa": kappa, "cell": ck, "status": "ok", "mn_max": mx[:, i].copy(),
                 "finite": bool(finite[i]), "max_mn_rate_hz": float(mx[:, i].max()), "seconds": sec}
                for i, rep in enumerate(r)]
    except Exception as exc:  # kept, not dropped
        return [{"replicate": rep, "kappa": kappa, "cell": ck, "status": "error",
                 "error": f"{type(exc).__name__}: {exc}", "seconds": round(time.time() - t0, 2)} for rep in reps]


# ----------------------------------------------------------------------------- calibration
def calibrate(replicates=kc.CALIBRATION_REPLICATES, kappas=kc.GRID, cells=None, *, T: float = kc.T_S, workers: int = 9,
              factor_table: dict | None = None, log=print, audit_dir: Path | None = None,
              require_a9_stimulus: bool = False) -> dict:
    from flybrain.authors_mcns import load_authors_wtable
    from organism.proprio_transduction import FACTORIAL

    reps = kc.check_replicates(replicates)
    ks = kc.check_kappas(kappas)
    cells = [dict(c) for c in (FACTORIAL if cells is None else cells)]
    table = mech.load_factor_table() if factor_table is None else factor_table
    f = mech.factor_vector(table)
    t0 = time.time()
    terc = kc.motor_neuron_terciles()
    mn_rows = np.array(terc["T1L"]["rows"] + terc["T1R"]["rows"], dtype=np.int64)
    states = kc.stimulus_states(T)
    seqs = {}
    stim_hash = hashlib.sha256()
    for c in cells:
        rows, I = kc.afferent_current_sequence(states, c)
        seqs[cell_key(c)] = (rows, I)
        stim_hash.update(I.tobytes())
    if require_a9_stimulus and stim_hash.hexdigest() not in (A9_STIMULUS_SHA256, A11_STIMULUS_SHA256):
        raise RuntimeError(f"stimulus SHA-256 {stim_hash.hexdigest()} is neither A9's {A9_STIMULUS_SHA256} "
                           f"nor A11's {A11_STIMULUS_SHA256}; refusing")
    log(f"stimulus ready in {time.time() - t0:.0f} s (sha256 {stim_hash.hexdigest()[:16]})")
    batches = [tuple(reps[i:i + BATCH]) for i in range(0, len(reps), BATCH)]
    jobs = [(b, k, cell_key(c)) for k in ks for c in cells for b in batches]
    results = []
    if workers <= 0:
        _init(seqs, mn_rows, T, f)
        for j in jobs:
            results.extend(_job(j))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(seqs, mn_rows, T, f)) as pool:
            futs = [pool.submit(_job, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs)):
                results.extend(fut.result())
                if (i + 1) % 16 == 0:
                    log(f"{len(results)}/{len(jobs) * len(batches[0])} runs, {time.time() - t0:.0f} s")
    rows_out, audit = [], {}
    for res in results:
        r = {k: res[k] for k in ("replicate", "kappa", "cell", "status", "seconds")}
        if res["status"] == "ok":
            r.update(kc.run_criteria(dict(zip(mn_rows.tolist(), res["mn_max"].tolist())), terc))
            r["max_mn_rate_hz"] = res["max_mn_rate_hz"]
            r["finite"] = res["finite"]
            audit[f"{res['kappa']:g}|{res['cell']}|{res['replicate']}"] = res["mn_max"]
        else:
            r["error"] = res["error"]
        rows_out.append(r)
    rows_out.sort(key=lambda r: (-r["kappa"], r["cell"], r["replicate"]))
    names = [cell_key(c) for c in cells]
    summary = kc.summarise(rows_out, ks, names)
    n_failed = sum(r["status"] != "ok" for r in rows_out)
    sizes_by_row = dict(enumerate(load_authors_wtable()["size"].to_numpy(np.float64)))
    orders = None
    if n_failed == 0:
        akeys = sorted(audit)
        orders = order_indices_from_audit(akeys, np.stack([audit[k] for k in akeys]), mn_rows, sizes_by_row, ks, names)
    ordered = orders is not None and size_ordered(orders)
    audit_path = None
    if audit_dir is not None:
        audit_dir.mkdir(parents=True, exist_ok=False)
        audit_path = audit_dir / "mn_max_rates_after_250ms.npz"
        # The array itself, so a later platform change cannot make this stimulus unrecoverable again.
        np.savez_compressed(audit_dir / "stimulus.npz", **{ck: I for ck, (_, I) in seqs.items()}, rows=seqs[names[0]][0])
        np.savez_compressed(audit_path, keys=np.array(sorted(audit)), mn_rows=mn_rows,
                            values=np.stack([audit[k] for k in sorted(audit)]))
    return {
        "replicates": list(reps), "kappas": list(ks), "cells": names, "T_s": T,
        "terciles": terc, "stimulus_sha256": stim_hash.hexdigest(),
        "runs": rows_out, **summary,
        "order_index": orders, "size_ordered": bool(ordered),
        "gate": gate(summary["kappa_star"], summary["label"], ordered),
        "n_runs": len(rows_out), "n_failed": n_failed,
        "n_nonfinite": sum(r.get("finite") is False for r in rows_out),
        "audit_file": None if audit_path is None else str(audit_path.relative_to(ROOT)),
        "audit_sha256": None if audit_path is None else kc.sha256(audit_path),
        "seconds": round(time.time() - t0, 1),
    }


def a9_reference_order_index() -> dict | None:
    """O_c of the A8 calibration (no factors), from A9's audit file if it is present with A9's hash."""
    from flybrain.authors_mcns import load_authors_wtable

    a9 = json.loads(A9_PATH.read_text())
    p = ROOT / a9["calibration"]["audit_file"]
    if not p.exists() or kc.sha256(p) != a9["calibration"]["audit_sha256"]:
        return None
    z = np.load(p)
    sizes_by_row = dict(enumerate(load_authors_wtable()["size"].to_numpy(np.float64)))
    return {"source": a9["calibration"]["audit_file"], "audit_sha256": a9["calibration"]["audit_sha256"],
            "order_index": {c: {k: v for k, v in o.items() if k != "kappa_rec"} for c, o in order_indices_from_audit(
                z["keys"], z["values"], z["mn_rows"], sizes_by_row, a9["grid"], a9["calibration"]["cells"]).items()}}


def frozen_document(cal: dict, table: dict) -> dict:
    import importlib.metadata as md

    from experiment.paper2_stage2B_run import EXPECTED_FROZEN_SHA256, FROZEN_PATH
    from flybrain.authors_mcns import W_PATH, WTABLE_PATH

    data = ROOT / "data" / "paper2"
    kstar = cal["kappa_star"]
    doc = {
        "what": "Stage 2M: equal-current afferent -> MN efficacy, kappa*_2M (amendment A10)",
        "status": cal["gate"]["status"],
        "gate": cal["gate"],
        "kappa_star": kstar,
        "effectiveness_label": cal["label"],
        "effective_by_cell": cal["effective_by_cell"],
        "size_ordered": cal["size_ordered"],
        "order_index": {c: {k: v for k, v in o.items() if k != "kappa_rec"} for c, o in (cal["order_index"] or {}).items()},
        "grid": list(kc.GRID),
        "criteria": {
            "active": f"rate > {kc.ACTIVE_HZ} Hz at any 1 ms sample after 250 ms",
            "terciles": "per leg, MNs sorted by wTable size, numpy.array_split into 3 by rank (as A8)",
            "C1": "no largest-tercile MN active (either leg)",
            "C2": "each leg: active MNs <= n_MN(leg) / 3",
            "pass": f"C1 and C2 together in >= {kc.PASS_FRACTION:.0%} of calibration replicates, in every cell",
            "kappa_star": "largest grid kappa passing in all 4 cells",
            "effective": f"per cell: >= {kc.EFFECTIVE_FRACTION:.0%} of replicates have >= 1 active smallest-tercile MN",
            "order_index": f"kappa_rec,j = smallest grid kappa with MN j active in >= {RECRUIT_FRACTION:.0%} of replicates; "
                           "O_c = Spearman(size_j, kappa_rec,j) over recruited MNs",
            "size_ordered": f"O_c > 0 in all 4 cells, each with >= {MIN_RECRUITED} recruited MNs",
            "gate": "ready iff kappa*_2M exists, label effective or mixed, and size-ordered",
        },
        "setup": {
            "network": "stage2M_network: afferent columns x kappa (A8), then MN rows x f_j = n_ref / n_j",
            "dn_drive": "off", "body": "not simulated", "r_star_hz": kc.R_STAR_HZ,
            "stimulus": "as A8: walking-clip transduction, both front legs, campaniform force from the A3 replay",
            "stimulus_sha256_A9": A9_STIMULUS_SHA256,
            "stimulus_sha256_A11": A11_STIMULUS_SHA256,
            "stimulus_sha256_used": cal["stimulus_sha256"],
            "integrator": "flybrain/rate_stepper_batch.py RK4, h = 0.1 ms, afferent input held per step; "
                          "bit-identical to flybrain/rate_stepper.py (tests/test_rate_stepper_batch.py)",
            "seed": kc.SEED, "parameter_block": kc.PARAM_BLOCK,
        },
        "factor_table": table,
        "factor_table_file": str(mech.FACTOR_TABLE_PATH.relative_to(ROOT)),
        "factor_table_file_sha256": kc.sha256(mech.FACTOR_TABLE_PATH),
        "a8_reference": a9_reference_order_index(),
        "calibration": cal,
        "stage2B_frozen_bridge_sha256": kc.sha256(FROZEN_PATH),
        "stage2B_frozen_bridge_expected": EXPECTED_FROZEN_SHA256,
        "stage2Bk_kappa_frozen_sha256": kc.sha256(A9_PATH),
        "stage2Bk_kappa_frozen_expected": A9_SHA256,
        "data_sha256": {
            "wTable": kc.sha256(WTABLE_PATH), "W": kc.sha256(W_PATH),
            "sensory_table": kc.sha256(data / "stage2B_sensory_table.json"),
            "sensory_norm": kc.sha256(data / "stage2B_sensory_norm.json"),
        },
        "code_sha256": {p: kc.sha256(ROOT / p) for p in CODE_FILES},
        "versions": {"flygym": md.version("flygym"), "mujoco": md.version("mujoco"), "numpy": md.version("numpy"),
                     "scipy": md.version("scipy")},
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        doc["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
        doc["git_dirty_paths"] = subprocess.check_output(["git", "status", "--porcelain"], text=True, cwd=ROOT).split("\n")
    except Exception:
        doc["git_commit"] = None
    doc["content_sha256"] = kc.canonical_hash(doc)
    return doc


def preflight(dirty_lines: list[str] | None = None) -> None:
    """The A7 bridge and the A9 kappa file (and their code) must still verify."""
    from experiment.paper2_kappa_run import kappa_preflight
    from experiment.paper2_stage2B_run import preflight as s2b_preflight

    s2b_preflight()
    doc = kappa_preflight(A9_PATH, A9_SHA256, dirty_lines=dirty_lines)
    for rel, h in doc["code_sha256"].items():
        if kc.sha256(ROOT / rel) != h:
            raise RuntimeError(f"{rel} differs from the code frozen with A9; refusing to run")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=9)
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    preflight()
    table = mech.load_factor_table()  # verified against a fresh build
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cal = calibrate(workers=a.workers, factor_table=table, audit_dir=AUDIT_DIR / f"paper2_stage2M_calibration_{stamp}",
                    require_a9_stimulus=True)
    doc = frozen_document(cal, table)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {out} kappa*_2M={doc['kappa_star']} label={doc['effectiveness_label']} "
          f"size_ordered={doc['size_ordered']} status={doc['status']} sha256={kc.sha256(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
