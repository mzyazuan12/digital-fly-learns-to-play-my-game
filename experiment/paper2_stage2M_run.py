"""Stage 2M runner (amendment A10): stage 2B runs with the equal-current afferent factors.

Reuses the stage 2B and 2B-kappa machinery: ``paper2_stage2B_run.preflight``
(A7 frozen bridge, its code and data), ``paper2_kappa_run.kappa_preflight``
(the A9 kappa file and its calibration code, unchanged), and the kappa runner's
worker set-up, transducer cache and per-run file format
(``paper2_kappa_run._setup / _transducer / _save``). The network is
``paper2_stage2M_mechanism.stage2M_network`` (DN drive on) built from the
factor table frozen inside data/paper2/stage2M_frozen.json, whose SHA-256 must
be given on the command line (committed in the follow-up amendment).

Arms:
  confirm   kappa = kappa*_2M; replicates 0-63; all five conditions x 4 cells.
            Refused unless the frozen gate status is "ready" (A10).
  scan      every grid kappa; replicates 0-15; closed loop, scrambled and
            mismatched x 4 cells (descriptive). Open loop and deafferented do
            not depend on afferent weights (the afferents are silent without
            sensory input), so they are not rerun.
  permuted  f permuted within each leg, seeds 0-3; kappa = kappa*_2M; closed
            loop x 4 cells; replicates 0-15 (descriptive size-specificity
            control). Refused if there is no kappa*_2M.

It computes **no** phase, lag, coherence or coordination read-out.

  .venv/bin/python -m experiment.paper2_stage2M_run --arm confirm --stage2m-sha256 <hash from the A10 follow-up amendment>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiment import paper2_kappa_run as kr
from experiment import paper2_stage2B_run as sr
from experiment import paper2_stage2M_mechanism as mech
from experiment.paper2_kappa_calibrate import GRID

ROOT = Path(__file__).resolve().parents[1]
STAGE2M_FROZEN_PATH = ROOT / "data" / "paper2" / "stage2M_frozen.json"
A9_PATH = ROOT / "data" / "paper2" / "stage2Bk_kappa_frozen.json"
A9_SHA256 = "0e59ac6b5be3f729b7e3560aa13395bb27311d42ac7dc93fac5be8bc92e0160a"  # amendment A9
STAGE2M_GUARDED = (
    "data/paper2/stage2M_frozen.json", "data/paper2/stage2M_factor_table.json",
    "experiment/paper2_stage2M_mechanism.py", "experiment/paper2_stage2M_calibrate.py", "experiment/paper2_stage2M_run.py",
)
ARMS = {
    "confirm": {"replicates": tuple(range(0, 64)), "conditions": ("open_loop", "deafferented", "closed_loop", "scrambled", "mismatched")},
    "scan": {"replicates": tuple(range(0, 16)), "conditions": ("closed_loop", "scrambled", "mismatched")},
    "permuted": {"replicates": tuple(range(0, 16)), "conditions": ("closed_loop",)},
}

_N: dict = {}


# ----------------------------------------------------------------------------- refusals
def stage2M_preflight(path: Path, expected_sha256: str, dirty_lines: list[str] | None = None,
                      verify_code: bool = True) -> dict:
    path = Path(path)
    got = sr.sha256(path)
    if got != expected_sha256:
        raise RuntimeError(f"stage 2M frozen SHA-256 {got} != expected {expected_sha256}; refusing to run")
    if dirty_lines is None:
        dirty_lines = [ln for ln in subprocess.check_output(
            ["git", "status", "--porcelain", "--", *STAGE2M_GUARDED], text=True, cwd=ROOT).splitlines() if ln.strip()]
    if dirty_lines:
        raise RuntimeError("stage 2M frozen file, factor table or stage 2M code not committed; refusing to run:\n"
                           + "\n".join(dirty_lines))
    doc = json.loads(path.read_text())
    if [float(k) for k in doc["grid"]] != list(GRID):
        raise RuntimeError("stage 2M grid differs from the A8 grid")
    if doc["kappa_star"] is not None and float(doc["kappa_star"]) not in GRID:
        raise RuntimeError("kappa*_2M is not on the A8 grid")
    table = doc["factor_table"]
    if mech.table_content_hash(table) != table["content_sha256"]:
        raise RuntimeError("frozen factor table does not match its content hash")
    mech.check_against_a10(table)
    if verify_code:
        for rel, h in doc.get("code_sha256", {}).items():
            if rel == "experiment/paper2_stage2M_run.py":
                continue
            if sr.sha256(ROOT / rel) != h:
                raise RuntimeError(f"{rel} differs from the code frozen with stage 2M; refusing to run")
    return doc


def kappas_for(arm: str, doc: dict, override=None) -> tuple[float, ...]:
    if arm in ("confirm", "permuted"):
        if doc["kappa_star"] is None:
            raise RuntimeError(f"the stage 2M calibration found no kappa*_2M; the {arm} arm is refused")
        if arm == "confirm" and doc.get("status") != "ready":
            raise RuntimeError(f"stage 2M gate status is {doc.get('status')!r}, not 'ready' (A10); the confirmatory arm is refused")
        ks = (float(doc["kappa_star"]),)
        if override is not None and tuple(float(k) for k in override) != ks:
            raise ValueError(f"the {arm} arm runs kappa*_2M only")
        return ks
    ks = tuple(GRID) if override is None else tuple(float(k) for k in override)
    bad = [k for k in ks if k not in GRID]
    if bad:
        raise ValueError(f"kappa values must be on the A8 grid; got {bad}")
    return ks


def variants_for(arm: str, override=None) -> tuple:
    if arm == "permuted":
        vs = tuple(f"perm{p}" for p in mech.PERMUTATION_SEEDS)
    else:
        vs = ("2M",)
    if override is not None:
        override = tuple(override)
        if arm != "permuted" or not set(override) <= set(vs):
            raise ValueError(f"arm {arm} runs variants {vs}")
        vs = override
    return vs


def factors_for(variant: str, table: dict) -> np.ndarray:
    if variant == "2M":
        return mech.factor_vector(table)
    if variant.startswith("perm"):
        return mech.permuted_factor_vector(table, int(variant[4:]))
    if variant == "identity_test_only":
        return np.ones(4310)
    raise ValueError(f"unknown factor variant {variant!r}")


# ----------------------------------------------------------------------------- worker
def _net(kappa: float, variant: str, table: dict):
    key = (kappa, variant)
    if key not in _N:
        _N.clear()  # one network per worker at a time (each is a full W copy)
        _N[key] = mech.stage2M_network(kr._W["base"], kappa, factors_for(variant, table), kr._W["aff"])
    return _N[key]


def _run_one(out_dir, settings, frozen, table, s2m_sha, kappa, variant, rep, condition, cell, surrogate=None,
             keep_state=False):
    from experiment.paper2_cosim import RunConfig, run

    sub = out_dir / "runs" / f"{variant}_kappa_{kappa:g}"
    name = f"rep{rep:03d}_{condition}" + (f"_{sr.cell_name(cell)}" if cell else "")
    meta = {"arm": settings["arm"], "kappa": kappa, "variant": variant, "stage2M_frozen_sha256": s2m_sha,
            "factor_table_sha256": table["content_sha256"], "condition": condition, "cell": cell, "replicate": rep,
            "r_star_hz": settings["r_star_hz"] if cell else None, "actuation": settings["actuation"],
            "frozen_sha256": sr.EXPECTED_FROZEN_SHA256, "file": f"{variant}_kappa_{kappa:g}/{name}.npz"}
    t0 = time.time()
    try:
        cfg = RunConfig(condition, rep, seed=frozen["parameter_block"]["seed"], T=frozen["integrator"]["T_s"],
                        hair_plate_directions=cell, r_star_hz=settings["r_star_hz"], record_state_every_tick=keep_state)
        res = run(cfg, net=_net(kappa, variant, table), params=kr._W["params"], body=kr._W["body"], bridge=kr._W["bridge"],
                  transducer=kr._transducer(cell, settings["r_star_hz"]) if cell else None, surrogate_source=surrogate)
        meta.update(seconds=round(time.time() - t0, 2), status="ok")
        kr._save(sub / f"{name}.npz", res, meta)
        return meta, res.get("state_every_tick")
    except Exception as exc:  # failures are kept
        meta.update(status="error", seconds=round(time.time() - t0, 2), error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc())
        (sub / f"{name}.error.json").write_text(json.dumps(meta, indent=1))
        return meta, None


def job(args) -> list[dict]:
    out_dir, settings, frozen, table, s2m_sha, kappa, variant, rep, cell, conditions = args
    kr._setup(settings, frozen)
    metas = []
    if cell is None:
        for c in conditions:
            metas.append(_run_one(out_dir, settings, frozen, table, s2m_sha, kappa, variant, rep, c, None)[0])
        return metas
    state = None
    for c in sr.FEEDBACK_ORDER:  # closed loop is written before its scrambled run
        if c not in conditions:
            continue
        if c == "scrambled":
            if state is None:
                metas.append({"condition": c, "replicate": rep, "cell": cell, "kappa": kappa, "variant": variant,
                              "status": "error", "error": "closed loop of this replicate/cell missing or failed"})
                continue
            metas.append(_run_one(out_dir, settings, frozen, table, s2m_sha, kappa, variant, rep, c, cell, surrogate=state)[0])
        else:
            meta, st = _run_one(out_dir, settings, frozen, table, s2m_sha, kappa, variant, rep, c, cell,
                                keep_state=(c == "closed_loop" and "scrambled" in conditions))
            if c == "closed_loop":
                state = st if meta["status"] == "ok" else None
            metas.append(meta)
    return metas


# ----------------------------------------------------------------------------- main
def run_stage2M_arm(arm: str, *, stage2m_sha256: str, stage2m_path: Path = STAGE2M_FROZEN_PATH, replicates=None,
                    kappas=None, variants=None, out: Path | None = None, workers: int = 9, conditions=None, cells=None,
                    frozen_path: Path = sr.FROZEN_PATH, dirty_lines=None, kappa_dirty_lines=None, stage2m_dirty_lines=None,
                    verify_code: bool = True, _test_variant: str | None = None) -> dict:
    from organism.proprio_transduction import FACTORIAL

    if arm not in ARMS:
        raise ValueError(f"arm must be one of {sorted(ARMS)}")
    spec = ARMS[arm]
    reps = sr.check_replicates(spec["replicates"] if replicates is None else replicates)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out) if out is not None else ROOT / "outputs" / f"paper2_stage2M_{arm}_{stamp}"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    frozen = sr.preflight(frozen_path, dirty_lines=dirty_lines)
    kr.kappa_preflight(A9_PATH, A9_SHA256, dirty_lines=kappa_dirty_lines)
    doc = stage2M_preflight(stage2m_path, stage2m_sha256, dirty_lines=stage2m_dirty_lines, verify_code=verify_code)
    table = doc["factor_table"]
    ks = kappas_for(arm, doc, kappas)
    vs = variants_for(arm, variants) if _test_variant is None else (_test_variant,)
    settings = dict(sr.arm_settings("primary", frozen))
    settings["arm"] = f"stage2M_{arm}"
    conditions = spec["conditions"] if conditions is None else tuple(conditions)
    if not set(conditions) <= set(spec["conditions"]):
        raise ValueError(f"arm {arm} runs only {sorted(spec['conditions'])}")
    cells = [dict(c) for c in (FACTORIAL if cells is None else cells)]
    base = [c for c in ("open_loop", "deafferented") if c in conditions]
    fb = [c for c in sr.FEEDBACK_ORDER if c in conditions]
    if "scrambled" in fb and "closed_loop" not in fb:
        raise ValueError("scrambled needs closed_loop in the same run")
    jobs = []
    for v in vs:
        for k in ks:
            for rep in reps:
                if base:
                    jobs.append((out, settings, frozen, table, stage2m_sha256, k, v, rep, None, tuple(base)))
                for cell in cells:
                    if fb:
                        jobs.append((out, settings, frozen, table, stage2m_sha256, k, v, rep, cell, tuple(fb)))
    for v in vs:
        for k in ks:
            (out / "runs" / f"{v}_kappa_{k:g}").mkdir(parents=True)
    report = {
        "what": f"Stage 2M {arm} runs (amendment A10); traces only, no read-outs",
        "arm": arm, "kappas": list(ks), "variants": list(vs), "kappa_star": doc["kappa_star"], "gate": doc.get("gate"),
        "stage2M_frozen_sha256": stage2m_sha256, "factor_table_sha256": table["content_sha256"],
        "replicates": list(reps), "conditions": list(conditions), "cells": cells, "settings": settings,
        "frozen_sha256": sr.EXPECTED_FROZEN_SHA256, "kappa_frozen_sha256": A9_SHA256,
        "afferent_independent_reused": None if base else {
            "conditions": ["open_loop", "deafferented"],
            "note": "afferents are silent without sensory input, so afferent weights do not act; stage 2B primary outputs serve",
            "source": kr.STAGE2B_PRIMARY_OUTPUT},
        "runner_sha256": sr.sha256(Path(__file__)),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(), "n_jobs": len(jobs), "runs": [],
    }
    rp = out / "report.json"
    rp.write_text(json.dumps(report, indent=1))
    t0 = time.time()
    if workers <= 0:
        for j in jobs:
            report["runs"].extend(job(j))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(job, j) for j in jobs]
            for i, f in enumerate(as_completed(futs)):
                try:
                    report["runs"].extend(f.result())
                except Exception as exc:
                    report["runs"].append({"status": "error", "error": f"job crashed: {type(exc).__name__}: {exc}"})
                if i % 9 == 0:
                    report["elapsed_s"] = round(time.time() - t0, 1)
                    rp.write_text(json.dumps(report, indent=1))
    report["runs"].sort(key=lambda m: (str(m.get("variant")), -m.get("kappa", 0), m.get("replicate", -1),
                                       str(m.get("cell")), m.get("condition", "")))
    report["n_runs"] = len(report["runs"])
    report["n_ok"] = sum(m.get("status") == "ok" for m in report["runs"])
    report["n_failed"] = report["n_runs"] - report["n_ok"]
    report["n_rates_invalid"] = sum(m.get("status") == "ok" and not m.get("rates_valid") for m in report["runs"])
    report["elapsed_s"] = round(time.time() - t0, 1)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["status"] = "finished"
    rp.write_text(json.dumps(report, indent=1))
    report["out"] = str(out)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--stage2m-sha256", required=True, help="SHA-256 of stage2M_frozen.json, as committed in the amendment")
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    r = run_stage2M_arm(a.arm, stage2m_sha256=a.stage2m_sha256, out=a.out, workers=a.workers)
    print(json.dumps({k: r[k] for k in ("out", "kappas", "variants", "n_runs", "n_ok", "n_failed", "n_rates_invalid",
                                         "elapsed_s")}, indent=1))
    return 0 if r["n_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
