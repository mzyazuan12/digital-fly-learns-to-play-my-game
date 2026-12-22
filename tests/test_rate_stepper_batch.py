"""BatchRateStepper must equal RateStepper bit for bit, replicate by replicate."""

import numpy as np
import pytest
from scipy.sparse import random as sprandom

from flybrain.rate_stepper import RateStepper
from flybrain.rate_stepper_batch import BatchRateStepper


def _params(n, m, rng):
    return (rng.normal(0.02, 0.002, (m, n)), rng.normal(1.0, 0.1, (m, n)),
            rng.normal(7.5, 0.6, (m, n)), rng.normal(200.0, 10.0, (m, n)))


@pytest.mark.parametrize("m", [1, 3, 16])
def test_bit_identical_on_random_network(m):
    rng = np.random.default_rng(m)
    n = 300
    W = sprandom(n, n, density=0.05, random_state=7, data_rvs=lambda k: rng.normal(0.3, 1.0, k)).tocsr()
    tau, gain, th, cap = _params(n, m, rng)
    b = BatchRateStepper(W, tau, gain, th, cap)
    singles = [RateStepper(W, tau[i], gain[i], th[i], cap[i], np.zeros(n)) for i in range(m)]
    I = np.zeros(n)
    for k in range(600):
        I[:10] = 40.0 * (1 + np.sin(k / 50.0))  # changes every step, as the afferent current does
        b.step(I)
        for s in singles:
            s.step(I)
    assert 10 < b.active.sum()
    for i, s in enumerate(singles):
        assert np.array_equal(b.R[:, i], s.R)


def test_silent_network_stays_exactly_zero():
    n = 50
    W = sprandom(n, n, density=0.1, random_state=1).tocsr()
    b = BatchRateStepper(W, *_params(n, 2, np.random.default_rng(0)))
    for _ in range(20):
        b.step(np.zeros(n))
    assert not b.active.any() and not b.R.any()


def test_stage2M_worker_matches_single_replicate_runs():
    """The calibration worker, 300 ms of the real network and stimulus, against RateStepper."""
    from experiment import paper2_kappa_calibrate as kc
    from experiment import paper2_stage2M_calibrate as c2
    from experiment import paper2_stage2M_mechanism as mech
    from experiment.paper2_cosim import Network
    from flybrain.pugliese_rate import RATE_MAX_HZ
    from organism.proprio_transduction import FACTORIAL

    cell = dict(FACTORIAL[0])
    rows, I = kc.afferent_current_sequence(kc.stimulus_states(0.4), cell)
    f = mech.factor_vector(mech.load_factor_table(verify=False))
    mn = mech.motor_neuron_rows()
    T, reps, kappa = 0.3, (960, 975, 1023), 0.2
    c2._W.clear()
    c2._init({"c": (rows, I)}, mn, T, f)
    got = c2._job((reps, kappa, "c"))
    c2._W.clear()
    net = mech.stage2M_network(Network.load(kc.SEED, kc.PARAM_BLOCK), kappa, f, kc.afferent_rows(), dn_off=True)
    buf = np.zeros(net.W.shape[0])
    for res in got:
        assert res["status"] == "ok"
        st, mx = net.stepper(res["replicate"], kc.H), np.zeros(len(mn))
        for k in range(int(round(T / kc.H))):
            buf[rows] = I[k]
            st.step(buf)
            if (k + 1) % kc.RECORD_EVERY == 0 and (k + 1) > kc.TRANSIENT_TICKS:
                np.maximum(mx, np.clip(st.R, 0.0, RATE_MAX_HZ)[mn], out=mx)
        assert np.array_equal(mx, res["mn_max"])
