"""LIFParams.e_inh: inhibition that levels off, without touching the published default."""

import numpy as np
import pytest

from flybrain.network import MixedDynamicsNetwork
from flybrain.neurons import E_INH_MV, LIFParams
from organism.toy import locomotor_connectome


def _net(e_inh, seed=0, noise=False):
    net = MixedDynamicsNetwork(locomotor_connectome(seed=0), LIFParams(dt=1.0, e_inh=e_inh), seed=seed)
    if not noise:
        net.intrinsic_noise_std = 0.0
        net.v.fill(net.v_rest)
    return net


def _hold(net, inhibition_mv, drive=0.0, ms=300):
    """Integrate every membrane under constant inhibition, given as its current-based shift at rest."""
    g = -np.float32(inhibition_mv) * net.one_minus_av / net.coupling
    everyone = np.ones(net.n, dtype=bool)
    d = np.full(net.n, drive, dtype=np.float32)
    for _ in range(ms):
        net.g_spike_inh.fill(g)
        net._integrate_with_reversal(everyone, d)
    return float(net.v[0])


def test_inhibition_never_passes_the_reversal_potential():
    for mv in (1.0, 11.0, 350.0, 1e5):
        v = _hold(_net(E_INH_MV), mv)
        assert E_INH_MV <= v < -52.0
    assert _hold(_net(E_INH_MV), 1e5) == pytest.approx(E_INH_MV, abs=0.01)


def test_weak_inhibition_at_rest_matches_the_published_model():
    assert _hold(_net(E_INH_MV), 0.1) == pytest.approx(-52.1, abs=0.002)


def test_without_inhibition_it_is_the_published_membrane():
    assert _hold(_net(E_INH_MV), 0.0, drive=5.0) == pytest.approx(-47.0, abs=1e-3)


def test_reversal_must_lie_below_rest():
    with pytest.raises(ValueError):
        LIFParams(e_inh=-50.0)


def test_compiled_and_numpy_paths_agree():
    nets = [_net(E_INH_MV, seed=3, noise=True) for _ in range(2)]
    nets[0].use_kernels, nets[1].use_kernels = True, False
    for net in nets:
        net.add_drive(np.arange(0, net.n, 2), 40.0)
    counts = [net.step(200) for net in nets]
    assert counts[0].sum() > 0 and np.array_equal(*counts) and np.array_equal(nets[0].v, nets[1].v)
    assert (nets[0].g_spike_inh <= 0).all() and (nets[0].g_spike >= 0).all()


def test_individual_keeps_its_physiology(tmp_path):
    from organism.fly import VirtualFly
    from organism.living_state import load_living_state, save_living_state

    fly = VirtualFly.birth("t", seed=4, directory=tmp_path / "t")
    assert fly.net.params.e_inh is None
    fly.net.set_inhibitory_reversal(E_INH_MV)
    fly.net.add_drive(np.arange(0, fly.net.n, 2), 40.0)
    fly.net.step(30)
    fly.save(tmp_path / "t")
    save_living_state(fly, tmp_path / "s.npz")
    again = VirtualFly.load(tmp_path / "t")
    load_living_state(again, tmp_path / "s.npz")
    assert again.net.params.e_inh == E_INH_MV
    assert np.array_equal(fly.net.step(30), again.net.step(30)) and np.array_equal(fly.net.v, again.net.v)


def test_changing_the_gain_keeps_what_was_learned():
    net = _net(E_INH_MV)
    net.plastic_component[0] = 0.5
    net._rebuild_weights()
    before = net.weight.copy()
    net.set_contact_gain(2 * net.params.contact_gain)
    assert np.allclose(net.weight, 2 * before) and net.plastic_component[0] == 0.5
