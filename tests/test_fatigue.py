"""Synapses and cells that tire, and transmitters that pass no fast current. All off by default."""

import math

import numpy as np
import pytest

from flybrain.network import MixedDynamicsNetwork
from flybrain.neurons import E_INH_MV, LIFParams
from organism.toy import locomotor_connectome


def _net(e_inh=E_INH_MV, seed=0):
    net = MixedDynamicsNetwork(locomotor_connectome(seed=0), LIFParams(dt=1.0, e_inh=e_inh), seed=seed)
    net.intrinsic_noise_std = 0.0
    return net


def _spiking_cell(net):
    return next(c for c in np.flatnonzero(~net.is_graded) if net.ptr[c + 1] > net.ptr[c])


@pytest.mark.parametrize("e_inh", [None, E_INH_MV])
def test_a_regular_train_settles_at_the_known_strength(e_inh):
    net, (f, tau), every = _net(e_inh), (0.77, 1006.0), 20
    net.reset()
    net.set_fatigue(depression=(f, tau))
    cell, sent = _spiking_cell(net), []
    for ms in range(4000):
        net.v.fill(net.v_rest)
        if ms % every == 0:
            net.v[cell] = net.v_th + 5.0
        if net.step(1)[cell]:
            sent.append(float(net.release_sent[cell]))
    keep = math.exp(-every / tau)
    assert sent[0] == pytest.approx(1.0)
    assert sent[1] == pytest.approx(1 - (1 - f) * keep, abs=1e-3)
    assert sent[-1] == pytest.approx((1 - keep) / (1 - f * keep), abs=2e-3)


def test_a_tired_synapse_delivers_less():
    net = _net()
    net.reset()
    net.set_fatigue(depression=(0.5, 1000.0))
    cell = _spiking_cell(net)
    target, weight = net.post[net.ptr[cell]], net.weight[net.ptr[cell]]
    net.release_sent[cell] = 0.25
    net._deliver([cell])
    assert (net.g_spike + net.g_spike_inh)[target] == pytest.approx(0.25 * weight)


def test_compiled_and_numpy_paths_agree():
    nets = [_net(seed=3) for _ in range(2)]
    nets[0].use_kernels, nets[1].use_kernels = True, False
    for net in nets:
        net.set_fatigue(depression=(0.77, 1006.0), adaptation=(2.0, 100.0))
        net.add_drive(np.arange(0, net.n, 2), 40.0)
    counts = [net.step(200) for net in nets]
    assert counts[0].sum() > 0 and np.array_equal(*counts) and np.array_equal(nets[0].v, nets[1].v)


def test_adaptation_slows_a_driven_cell_and_spares_rested_ones():
    net = _net()
    cells = np.flatnonzero(~net.is_graded)[:2]
    net.weight.fill(0.0)
    net.set_fatigue(adaptation=(2.0, 100.0), rested=cells[1:])
    net.add_drive(cells, 20.0)
    tired, rested = net.step(500)[cells]
    assert 0 < tired < 0.7 * rested


def test_slow_transmitters_pass_no_fast_current_and_stay_off():
    net = _net()
    cell = _spiking_cell(net)
    own = slice(net.ptr[cell], net.ptr[cell + 1])
    others = np.ones(net.weight.size, dtype=bool)
    others[own] = False
    before = net.weight.copy()
    net.set_slow_transmitters([cell])
    net.set_contact_gain(net.params.contact_gain)  # a rebuild must not bring them back
    assert not net.weight[own].any() and np.array_equal(net.weight[others], before[others])
    net.set_slow_transmitters([])
    assert np.array_equal(net.weight, before)


def test_impossible_values_are_refused():
    net = _net()
    for bad in ({"depression": (0.0, 100.0)}, {"depression": (1.2, 100.0)}, {"adaptation": (-1.0, 100.0)}):
        with pytest.raises(ValueError):
            net.set_fatigue(**bad)
