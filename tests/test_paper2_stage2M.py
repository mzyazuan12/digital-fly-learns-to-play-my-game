"""Stage 2M (amendment A10): equal-current factors, calibration and runner.

- Factor table: 44 contacted MNs (30 L, 14 R), n_ref = 28, 140 entries, as A10 states.
- f = 1 reproduces the A8 kappa network bit for bit; kappa = 1 and f = 1 reproduce Network.W.
- Only the 140 (afferent column x contacted-MN row) entries change; every contacted MN
  gets total afferent weight 0.03 * kappa * 28; no new non-zeros; no sign changes.
- Open loop does not depend on the factors (afferents are silent without input).
- Order index, gate, permutation control.
- Refusals in calibration and runner; f = 1 at kappa = 1 reproduces the stage 2B runner.
- Frozen A7/A9 files and their hashed code still verify.
- No coordination read-out code in the stage 2M modules (AST).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from experiment import paper2_kappa_calibrate as kc
from experiment import paper2_stage2B_run as sr
from experiment import paper2_stage2M_calibrate as mc
from experiment import paper2_stage2M_mechanism as mech
from experiment import paper2_stage2M_run as mr

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def net():
    from experiment.paper2_cosim import Network

    return Network.load()


@pytest.fixture(scope="module")
def table():
    return mech.load_factor_table()  # verified against a fresh build from W / wTable


def _entry_rows(W):
    return np.repeat(np.arange(W.shape[0]), np.diff(W.indptr))


# --------------------------------------------------------------------------- factor table
def test_factor_table_matches_a10(table):
    assert table["n_ref"] == 28.0
    assert table["n_contacted"] == 44 and table["n_contacted_by_leg"] == {"T1L": 30, "T1R": 14}
    assert table["n_entries"] == 140 and table["n_synapses"] == 2133
    assert (table["n_amplified"], table["n_reduced"], table["n_unity"]) == (21, 21, 2)
    assert table["f_range"][0] == pytest.approx(28 / 302) and table["f_range"][1] == pytest.approx(5.6)
    mn = set(mech.motor_neuron_rows().tolist())
    aff = set(kc.afferent_rows().tolist())
    for r in table["rows"]:
        assert r["row"] in mn and r["f_j"] == 28.0 / r["n_j"]
        assert sum(r["afferent_contacts"].values()) == r["n_j"] and {int(k) for k in r["afferent_contacts"]} <= aff
    # A10 statements about contacts by tercile
    by = lambda leg, terc: sum(r["leg"] == leg and r["tercile"] == terc for r in table["rows"])  # noqa: E731
    assert (by("T1L", "smallest"), by("T1L", "largest"), by("T1R", "smallest")) == (5, 18, 0)


def test_factor_table_file_refuses_tampering(tmp_path, table):
    bad = dict(table)
    bad["rows"] = [dict(r) for r in table["rows"]]
    bad["rows"][0]["f_j"] = 1.0
    p = tmp_path / "t.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="content hash"):
        mech.load_factor_table(p, verify=False)
    with pytest.raises(FileExistsError):
        mech.main(["--out", str(mech.FACTOR_TABLE_PATH)])


# --------------------------------------------------------------------------- W construction
def test_identity_factors_reproduce_kappa_network_bit_for_bit(net):
    aff = kc.afferent_rows()
    ones = np.ones(net.W.shape[0])
    for kappa in kc.GRID:
        a = mech.stage2M_network(net, kappa, ones, aff).W
        b = kc.kappa_network(net, kappa, aff).W
        assert np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
        assert np.array_equal(a.data.view(np.uint64), b.data.view(np.uint64)), kappa
    one = mech.stage2M_network(net, 1.0, ones, aff).W
    assert np.array_equal(one.data.view(np.uint64), net.W.data.view(np.uint64)) and one.data is not net.W.data


def test_only_the_140_entries_change(net, table):
    aff = kc.afferent_rows()
    f = mech.factor_vector(table)
    contacted = np.array([r["row"] for r in table["rows"]])
    unity = np.array([r["row"] for r in table["rows"] if r["f_j"] == 1.0])
    before = net.W.data.copy()
    for kappa in (1.0, 0.1, 0.02, 0.001):
        Wk = kc.kappa_network(net, kappa, aff).W
        W2 = mech.stage2M_network(net, kappa, f, aff).W
        assert np.array_equal(W2.indptr, Wk.indptr) and np.array_equal(W2.indices, Wk.indices)  # no new entries
        rows = _entry_rows(W2)
        in_block = np.isin(W2.indices, aff) & np.isin(rows, contacted)
        assert in_block.sum() == 140
        changed = W2.data != Wk.data
        assert np.all(in_block[changed])  # nothing outside the A x C block changes
        n_unity = int((in_block & np.isin(rows, unity)).sum())
        assert changed.sum() == 140 - n_unity and n_unity > 0
        assert np.all(np.sign(W2.data) == np.sign(Wk.data))
        tot = np.asarray(W2[contacted][:, aff].sum(axis=1)).ravel()
        assert np.allclose(tot, 0.03 * kappa * 28.0, rtol=1e-12, atol=0)
        # rows outside C keep the kappa-network afferent weight
        other = np.setdiff1d(mech.motor_neuron_rows(), contacted)
        assert W2[other][:, aff].nnz == 0
    assert np.array_equal(net.W.data, before)  # the cached base network is not mutated


def test_open_loop_does_not_depend_on_factors(net, table):
    f = mech.factor_vector(table)
    base = net.stepper(960).run(T=0.3)
    alt = mech.stage2M_network(net, 0.1, f).stepper(960).run(T=0.3)
    assert np.array_equal(base, alt)
    aff = kc.afferent_rows()
    assert base[aff].max() == 0.0  # afferents silent without sensory input


def test_permuted_factors(table):
    f = mech.factor_vector(table)
    for p in mech.PERMUTATION_SEEDS:
        g = mech.permuted_factor_vector(table, p)
        assert np.array_equal(g, mech.permuted_factor_vector(table, p))  # seed-reproducible
        assert not np.array_equal(g, f)
        for leg in ("T1L", "T1R"):
            rows = [r["row"] for r in table["rows"] if r["leg"] == leg]
            assert sorted(g[rows].tolist()) == sorted(f[rows].tolist())  # per-leg multiset kept
        mask = np.ones(f.size, bool)
        mask[[r["row"] for r in table["rows"]]] = False
        assert np.all(g[mask] == 1.0)
    assert not np.array_equal(mech.permuted_factor_vector(table, 0), mech.permuted_factor_vector(table, 1))
    with pytest.raises(ValueError):
        mech.permuted_factor_vector(table, 4)


# --------------------------------------------------------------------------- order index and gate
def test_order_index_synthetic():
    ks = (0.1, 0.01, 0.001)
    sizes = np.arange(1.0, 13.0)  # 12 MNs
    # size-ordered: smaller MNs recruited at smaller kappa
    ordered = {0.001: (sizes <= 4).astype(float), 0.01: (sizes <= 8).astype(float), 0.1: np.ones(12)}
    from scipy.stats import spearmanr

    o = mc.order_index(ordered, sizes, ks)
    expected = spearmanr(sizes, [0.001] * 4 + [0.01] * 4 + [0.1] * 4)[0]
    assert o["O"] == pytest.approx(expected) and o["O"] > 0.9
    assert o["n_recruited"] == 12 and o["valid"] and o["n_non_monotone"] == 0
    assert o["kappa_rec"][:4] == [0.001] * 4 and o["kappa_rec"][-1] == 0.1
    reverse = {k: v[::-1] for k, v in ordered.items()}
    r = mc.order_index(reverse, sizes, ks)
    assert r["O"] == pytest.approx(-o["O"]) and r["valid"]
    few = {0.001: np.r_[1.0, np.zeros(11)], 0.01: np.r_[1.0, 1.0, np.zeros(10)], 0.1: np.r_[np.ones(5), np.zeros(7)]}
    fo = mc.order_index(few, sizes, ks)
    assert fo["n_recruited"] == 5 and fo["O"] > 0 and not fo["valid"]  # 5 < 10 recruited
    unrecruited = mc.order_index({k: np.zeros(12) for k in ks}, sizes, ks)
    assert unrecruited["O"] is None and not unrecruited["valid"]
    blip = {0.001: np.r_[1.0, np.zeros(11)], 0.01: np.zeros(12), 0.1: np.ones(12)}
    b = mc.order_index(blip, sizes, ks)
    assert b["n_non_monotone"] == 1 and b["kappa_rec"][0] == 0.001
    assert mc.size_ordered({"a": o, "b": o}) and not mc.size_ordered({"a": o, "b": r})


def test_order_index_reproduces_a8_reference():
    ref = mc.a9_reference_order_index()
    if ref is None:
        pytest.skip("A9 audit file not present with its recorded hash")
    got = {c: round(v["O"], 2) for c, v in ref["order_index"].items()}
    assert got == {"protraction-extension": -0.15, "protraction-flexion": -0.21,
                   "retraction-extension": -0.26, "retraction-flexion": -0.23}


def test_gate():
    assert mc.gate(0.05, "effective", True)["status"] == "ready"
    assert mc.gate(0.05, "mixed", True)["status"] == "ready"
    assert mc.gate(0.05, "feedback ineffective", True)["status"] == "not_ready"
    assert mc.gate(0.05, "effective", False)["status"] == "not_ready"
    g = mc.gate(None, "no grid kappa meets C1 and C2", False)
    assert g["status"] == "not_ready" and not g["confirmatory_test"] and len(g["reasons"]) == 2


# --------------------------------------------------------------------------- calibration
def test_calibration_refusals(tmp_path):
    out = tmp_path / "f.json"
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        mc.main(["--out", str(out)])
    assert out.read_text() == "{}"
    with pytest.raises(ValueError):
        mc.calibrate([0], workers=0)
    with pytest.raises(ValueError):
        mc.calibrate([960], kappas=[0.7], workers=0)


def test_calibration_refuses_a_stimulus_other_than_a9s():
    pytest.importorskip("flygym")
    from organism.proprio_transduction import FACTORIAL

    with pytest.raises(RuntimeError, match="stimulus SHA-256"):
        mc.calibrate([960], kappas=[1.0], cells=[FACTORIAL[0]], T=0.5, workers=0, log=lambda *a: None,
                     require_a9_stimulus=True)


def test_small_calibration_end_to_end(table):
    pytest.importorskip("flygym")
    from organism.proprio_transduction import FACTORIAL

    res = mc.calibrate([960, 961], kappas=[1.0, 0.001], cells=[FACTORIAL[0]], T=0.5, workers=0,
                       factor_table=table, log=lambda *a: None)
    assert res["n_runs"] == 4 and res["n_failed"] == 0
    assert set(res["table"]) == {"1", "0.001"}
    assert set(res["order_index"]) == {"protraction-flexion"}
    assert res["gate"]["status"] in ("ready", "not_ready")


# --------------------------------------------------------------------------- runner
def _stage2m_file(tmp_path, table, kappa_star=0.05, status="ready", name="s2m.json"):
    p = tmp_path / name
    p.write_text(json.dumps({"grid": list(kc.GRID), "kappa_star": kappa_star, "status": status,
                             "gate": {"status": status}, "factor_table": table}))
    return p, sr.sha256(p)


def test_runner_refusals(tmp_path, table):
    p, sha = _stage2m_file(tmp_path, table)
    kw = dict(stage2m_path=p, stage2m_dirty_lines=[], workers=0)
    with pytest.raises(RuntimeError, match="stage 2M frozen SHA-256"):
        mr.run_stage2M_arm("scan", stage2m_sha256="0" * 64, replicates=[0], out=tmp_path / "a", **kw)
    with pytest.raises(RuntimeError, match="not committed"):
        mr.stage2M_preflight(p, sha, dirty_lines=["?? data/paper2/stage2M_frozen.json"])
    np_, nsha = _stage2m_file(tmp_path, table, status="not_ready", name="nr.json")
    with pytest.raises(RuntimeError, match="not 'ready'"):
        mr.run_stage2M_arm("confirm", stage2m_sha256=nsha, stage2m_path=np_, stage2m_dirty_lines=[], workers=0,
                           out=tmp_path / "b")
    none, nonesha = _stage2m_file(tmp_path, table, kappa_star=None, status="not_ready", name="none.json")
    for arm in ("confirm", "permuted"):
        with pytest.raises(RuntimeError, match="no kappa"):
            mr.run_stage2M_arm(arm, stage2m_sha256=nonesha, stage2m_path=none, stage2m_dirty_lines=[], workers=0,
                               out=tmp_path / f"c_{arm}")
    with pytest.raises(ValueError, match="grid"):
        mr.run_stage2M_arm("scan", stage2m_sha256=sha, replicates=[0], kappas=[0.7], out=tmp_path / "d", **kw)
    with pytest.raises(ValueError):
        mr.run_stage2M_arm("scan", stage2m_sha256=sha, replicates=[960], out=tmp_path / "e", **kw)
    with pytest.raises(ValueError, match="only"):
        mr.run_stage2M_arm("scan", stage2m_sha256=sha, replicates=[0], conditions=["open_loop"], out=tmp_path / "f", **kw)
    with pytest.raises(ValueError, match="only"):
        mr.run_stage2M_arm("permuted", stage2m_sha256=sha, replicates=[0], conditions=["scrambled"],
                           out=tmp_path / "g", **kw)
    with pytest.raises(ValueError, match="kappa\\*_2M only"):
        mr.run_stage2M_arm("confirm", stage2m_sha256=sha, kappas=[0.1], out=tmp_path / "h", **kw)
    with pytest.raises(ValueError, match="variants"):
        mr.run_stage2M_arm("scan", stage2m_sha256=sha, replicates=[0], variants=["perm0"], out=tmp_path / "i", **kw)
    (tmp_path / "j").mkdir()
    with pytest.raises(FileExistsError):
        mr.run_stage2M_arm("scan", stage2m_sha256=sha, replicates=[0], out=tmp_path / "j", **kw)
    bad = dict(table)
    bad["n_ref"] = 27.0
    bp, bsha = _stage2m_file(tmp_path, bad, name="bad.json")
    with pytest.raises(RuntimeError):
        mr.run_stage2M_arm("scan", stage2m_sha256=bsha, stage2m_path=bp, stage2m_dirty_lines=[], replicates=[0],
                           workers=0, out=tmp_path / "k")
    for q in ("a", "b", "c_confirm", "c_permuted", "d", "e", "f", "g", "h", "i", "k"):
        assert not (tmp_path / q).exists(), q


def test_arm_definitions(table):
    assert mr.ARMS["confirm"]["replicates"] == tuple(range(64))
    assert set(mr.ARMS["confirm"]["conditions"]) == {"open_loop", "deafferented", "closed_loop", "scrambled", "mismatched"}
    assert mr.ARMS["scan"]["replicates"] == tuple(range(16)) and mr.ARMS["scan"]["conditions"] == ("closed_loop", "scrambled", "mismatched")
    assert mr.ARMS["permuted"]["replicates"] == tuple(range(16)) and mr.ARMS["permuted"]["conditions"] == ("closed_loop",)
    doc = {"grid": list(kc.GRID), "kappa_star": 0.05, "status": "ready"}
    assert mr.kappas_for("confirm", doc) == (0.05,) and mr.kappas_for("permuted", doc) == (0.05,)
    assert mr.kappas_for("scan", doc) == kc.GRID
    assert mr.variants_for("permuted") == ("perm0", "perm1", "perm2", "perm3") and mr.variants_for("confirm") == ("2M",)
    assert np.array_equal(mr.factors_for("2M", table), mech.factor_vector(table))


def test_runner_identity_factors_reproduce_stage2b_bit_for_bit(tmp_path, table):
    pytest.importorskip("flygym")
    from organism.proprio_transduction import FACTORIAL

    p, sha = _stage2m_file(tmp_path, table)
    a = sr.run_arm("primary", replicates=[0], out=tmp_path / "s2b", workers=0, conditions=["closed_loop"],
                   cells=[FACTORIAL[0]])
    b = mr.run_stage2M_arm("scan", stage2m_sha256=sha, stage2m_path=p, stage2m_dirty_lines=[], replicates=[0],
                           kappas=[1.0], out=tmp_path / "m", workers=0, conditions=["closed_loop"], cells=[FACTORIAL[0]],
                           _test_variant="identity_test_only")
    assert a["n_ok"] == b["n_ok"] == 1
    fa = np.load(tmp_path / "s2b" / "runs" / "rep000_closed_loop_protraction-flexion.npz")
    fb = np.load(tmp_path / "m" / "runs" / "identity_test_only_kappa_1" / "rep000_closed_loop_protraction-flexion.npz")
    for key in ("rates_hz", "rows", "angle", "velocity", "actuator_force", "command", "afferent_current"):
        assert np.array_equal(fa[key], fb[key]), key
    meta = json.loads(str(fb["meta"]))
    assert meta["stage2M_frozen_sha256"] == sha and meta["kappa"] == 1.0


# --------------------------------------------------------------------------- frozen files
def test_frozen_a7_a9_files_and_code_still_verify():
    assert sr.sha256(sr.FROZEN_PATH) == sr.EXPECTED_FROZEN_SHA256
    assert sr.sha256(mc.A9_PATH) == mc.A9_SHA256 == mr.A9_SHA256
    a9 = json.loads(mc.A9_PATH.read_text())
    for rel, h in a9["code_sha256"].items():
        assert sr.sha256(ROOT / rel) == h, rel
    a7 = json.loads(sr.FROZEN_PATH.read_text())
    for rel, h in a7["code_sha256"].items():
        assert sr.sha256(ROOT / rel) == h, rel


# --------------------------------------------------------------------------- no read-outs
@pytest.mark.parametrize("module", ["experiment/paper2_stage2M_mechanism.py", "experiment/paper2_stage2M_calibrate.py",
                                    "experiment/paper2_stage2M_run.py"])
def test_no_coordination_readout(module):
    tree = ast.parse((ROOT / module).read_text())
    banned_modules = {"experiment.leg_coordination", "scipy.signal", "experiment.pugliese_rate_mcns_dng100",
                      "experiment.paper2_stage2B_readout"}
    banned_names = {"lag_cycles", "plv", "period_autocorr", "circ_stats", "replicate_readouts", "null_pairs",
                    "hilbert", "correlate", "csd", "coherence", "angle", "unwrap", "compute_oscillation_score",
                    "within_leg", "between_legs"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module not in banned_modules, node.module
            assert not {a.name for a in node.names} & banned_names
        elif isinstance(node, ast.Import):
            assert not {a.name for a in node.names} & banned_modules
        elif isinstance(node, ast.Attribute):
            assert node.attr not in banned_names, node.attr
        elif isinstance(node, ast.Name):
            assert node.id not in banned_names, node.id
