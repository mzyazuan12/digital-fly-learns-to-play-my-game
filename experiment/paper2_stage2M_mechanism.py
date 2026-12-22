"""Stage 2M (amendment A10): equal-current afferent -> motor-neuron efficacy.

ENGINEERED. For each front-leg motor neuron j (wTable ``motor module`` set; 129
rows) with n_j > 0 synapses from the 31 included afferents A, the afferents'
synapses onto j are multiplied by

    f_j = n_ref / n_j,   n_ref = median of n_j over the contacted MNs (= 28),

so every contacted motor neuron receives the same total afferent weight,
0.03 * kappa * n_ref. f_j = 1 for every other row. kappa multiplies all
outgoing afferent synapses, exactly as amendment A8
(experiment.paper2_kappa_calibrate.scale_afferent_columns). In the post x pre
CSR matrix of experiment.paper2_cosim.Network:

    W2M[j, i] = kappa * f_j * W[j, i]   i in A, j a motor neuron
              = kappa * W[j, i]         i in A, j not a motor neuron
              = W[j, i]                 i not in A

The rule touches the 140 non-zero entries in rows C (contacted MNs) x columns A
and creates none. Entries with f_j = 1 (n_j = n_ref) keep their kappa-network
value bit for bit, and with f = 1 everywhere the result is the A8 kappa network
bit for bit (the factor is applied only where f_j != 1, after kappa).

The size-specificity control (A10, descriptive) permutes f among the contacted
MNs of each leg with fixed seeds.

Build the factor table (refuses to overwrite):
  .venv/bin/python -m experiment.paper2_stage2M_mechanism
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FACTOR_TABLE_PATH = ROOT / "data" / "paper2" / "stage2M_factor_table.json"
SENSORY_TABLE_PATH = ROOT / "data" / "paper2" / "stage2B_sensory_table.json"
N_REF_A10 = 28.0  # stated in amendment A10
N_CONTACTED_A10 = 44
N_ENTRIES_A10 = 140
PERMUTATION_SEEDS = (0, 1, 2, 3)
PERMUTATION_SALT = 20261119  # default_rng([PERMUTATION_SALT, p]) (design §7.2)
SIDE_LEG = {"L": "T1L", "R": "T1R"}
TABLE_KEYS_FOR_HASH = ("rule", "n_ref", "n_contacted", "n_entries", "n_synapses", "rows", "data_sha256")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- connectome counts
def afferent_rows() -> np.ndarray:
    from experiment.paper2_kappa_calibrate import afferent_rows as _rows

    return _rows()


def motor_neuron_rows() -> np.ndarray:
    from flybrain.authors_mcns import load_authors_wtable

    t = load_authors_wtable()
    rows = np.flatnonzero(t["motor module"].notna().to_numpy())
    if rows.size != 129:
        raise RuntimeError(f"expected 129 front-leg motor neurons, found {rows.size}")
    return rows


def afferent_mn_counts(W_counts: np.ndarray, aff_rows: np.ndarray, mn_rows: np.ndarray) -> np.ndarray:
    """n_j: synapses from the included afferents onto each motor neuron (W_counts is pre x post)."""
    sub = np.asarray(W_counts)[np.ix_(aff_rows, mn_rows)]
    if np.any(sub < 0):
        raise RuntimeError("an included afferent has a negative (inhibitory) output entry")
    return sub.sum(axis=0)


def build_factor_table() -> dict:
    """The f_j table from the shipped W and wTable (no simulation)."""
    from experiment.paper2_kappa_calibrate import motor_neuron_terciles
    from flybrain.authors_mcns import W_PATH, WTABLE_PATH, load_authors_W, load_authors_wtable

    t = load_authors_wtable()
    W, pre, post = load_authors_W()
    body_ids = t["bodyId"].to_numpy(np.int64)
    if not (np.array_equal(pre, body_ids) and np.array_equal(post, body_ids)):
        raise RuntimeError("W row/column order differs from the wTable")
    aff = afferent_rows()
    mn = motor_neuron_rows()
    n = afferent_mn_counts(W, aff, mn)
    contacted = n > 0
    n_ref = float(np.median(n[contacted]))
    size = t["size"].to_numpy(np.float64)
    s_norm = size / float(np.nanmedian(size))
    terc = motor_neuron_terciles()
    tercile_of = {r: (leg, k) for leg, d in terc.items() for k in ("smallest", "middle", "largest") for r in d[k]}
    rows = []
    for j, nj in zip(mn[contacted], n[contacted]):
        side = str(t["somaSide"].iloc[j])
        contacts = {int(i): int(W[i, j]) for i in aff if W[i, j] != 0}
        rows.append({
            "row": int(j), "bodyId": int(body_ids[j]), "type": str(t["type"].iloc[j]),
            "instance": str(t["instance"].iloc[j]), "somaSide": side, "leg": SIDE_LEG[side],
            "motor_module": str(t["motor module"].iloc[j]), "size": float(size[j]), "s_norm": float(s_norm[j]),
            "tercile": tercile_of[int(j)][1], "n_j": int(nj), "f_j": n_ref / float(nj),
            "afferent_contacts": contacts,
        })
    table = {
        "what": "Stage 2M equal-current afferent -> MN factors (amendment A10); ENGINEERED",
        "rule": "f_j = n_ref / n_j for front-leg MNs with n_j > 0 synapses from the 31 included afferents; "
                "f_j = 1 otherwise; applied after kappa to the afferent columns x MN rows of the post x pre W",
        "n_ref": n_ref,
        "n_ref_definition": "median of n_j over contacted MNs",
        "n_contacted": int(contacted.sum()),
        "n_contacted_by_leg": {leg: sum(r["leg"] == leg for r in rows) for leg in ("T1L", "T1R")},
        "n_entries": int(sum(len(r["afferent_contacts"]) for r in rows)),
        "n_synapses": int(n.sum()),
        "n_amplified": int(sum(r["f_j"] > 1 for r in rows)),
        "n_reduced": int(sum(r["f_j"] < 1 for r in rows)),
        "n_unity": int(sum(r["f_j"] == 1 for r in rows)),
        "f_range": [min(r["f_j"] for r in rows), max(r["f_j"] for r in rows)],
        "rows": rows,
        "data_sha256": {"W": sha256(W_PATH), "wTable": sha256(WTABLE_PATH), "sensory_table": sha256(SENSORY_TABLE_PATH)},
    }
    check_against_a10(table)
    table["content_sha256"] = table_content_hash(table)
    return table


def check_against_a10(table: dict) -> None:
    if table["n_ref"] != N_REF_A10 or table["n_contacted"] != N_CONTACTED_A10 or table["n_entries"] != N_ENTRIES_A10:
        raise RuntimeError(
            f"factor table (n_ref {table['n_ref']}, {table['n_contacted']} MNs, {table['n_entries']} entries) "
            f"differs from amendment A10 ({N_REF_A10}, {N_CONTACTED_A10}, {N_ENTRIES_A10})")


def table_content_hash(table: dict) -> str:
    body = {k: table[k] for k in TABLE_KEYS_FOR_HASH}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_factor_table(path: Path = FACTOR_TABLE_PATH, *, verify: bool = True) -> dict:
    """Load the written table; with verify, it must equal a fresh build from the shipped data."""
    table = json.loads(Path(path).read_text())
    if table_content_hash(table) != table["content_sha256"]:
        raise RuntimeError(f"{path}: content hash does not match its contents")
    if verify:
        fresh = build_factor_table()
        if fresh["content_sha256"] != table["content_sha256"]:
            raise RuntimeError(f"{path} differs from the factor table built from the current W/wTable")
    check_against_a10(table)
    return table


# ----------------------------------------------------------------------------- factors -> W
def factor_vector(table: dict, n_neurons: int = 4310) -> np.ndarray:
    f = np.ones(int(n_neurons), dtype=np.float64)
    for r in table["rows"]:
        f[r["row"]] = float(r["f_j"])
    return f


def permuted_factor_vector(table: dict, p: int, n_neurons: int = 4310) -> np.ndarray:
    """f permuted among the contacted MNs of each leg (seed default_rng([20261119, p]))."""
    if int(p) not in PERMUTATION_SEEDS:
        raise ValueError(f"permutation seed must be one of {PERMUTATION_SEEDS}")
    rng = np.random.default_rng([PERMUTATION_SALT, int(p)])
    f = np.ones(int(n_neurons), dtype=np.float64)
    for leg in ("T1L", "T1R"):
        rs = [r for r in table["rows"] if r["leg"] == leg]
        vals = np.array([r["f_j"] for r in rs], dtype=np.float64)
        perm = rng.permutation(len(rs))
        for r, v in zip(rs, vals[perm]):
            f[r["row"]] = v
    return f


def stage2M_W(W, aff_rows: np.ndarray, kappa: float, f: np.ndarray):
    """Copy of the post x pre CSR W: afferent columns times kappa (A8), then times f_j on rows with f_j != 1."""
    from experiment.paper2_kappa_calibrate import scale_afferent_columns

    Wk = scale_afferent_columns(W, aff_rows, kappa)  # a copy
    f = np.asarray(f, dtype=np.float64)
    if f.shape != (Wk.shape[0],):
        raise ValueError("f must have one entry per neuron (row)")
    row_of = np.repeat(np.arange(Wk.shape[0]), np.diff(Wk.indptr))
    sel = np.isin(Wk.indices, aff_rows) & (f[row_of] != 1.0)
    Wk.data[sel] = Wk.data[sel] * f[row_of[sel]]
    return Wk


def stage2M_network(net, kappa: float, f: np.ndarray, aff_rows: np.ndarray | None = None, *, dn_off: bool = False):
    """A copy of a loaded paper2_cosim.Network with the stage 2M W (and optionally no DN drive)."""
    aff_rows = afferent_rows() if aff_rows is None else aff_rows
    kw = {"W": stage2M_W(net.W, aff_rows, kappa, f)}
    if dn_off:
        kw["dn_input"] = np.zeros_like(net.dn_input)
    return dataclasses.replace(net, **kw)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=FACTOR_TABLE_PATH)
    a = p.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite {a.out}")
    table = build_factor_table()
    table["generated_utc"] = datetime.now(timezone.utc).isoformat()
    try:
        table["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
    except Exception:
        table["git_commit"] = None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(table, indent=1) + "\n")
    print(json.dumps({k: table[k] for k in ("n_ref", "n_contacted", "n_contacted_by_leg", "n_entries", "n_synapses",
                                             "n_amplified", "n_reduced", "n_unity", "f_range", "content_sha256")},
                     indent=1))
    print(f"wrote {a.out} sha256={sha256(a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
