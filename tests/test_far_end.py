"""Sense cells fire at their far end: synapses on their endings can only turn their release down. Off by default."""

import numpy as np
import pytest

from flybrain.network import MixedDynamicsNetwork
from flybrain.neurons import E_INH_MV, LIFParams
from organism.toy import locomotor_connectome


def _net(e_inh=E_INH_MV, seed=0):
    net = MixedDynamicsNetwork(locomotor_connectome(seed=0), LIFParams(dt=1.0, e_inh=e_inh), seed=seed)
    net.intrinsic_noise_std = 0.0
    net.v.fill(net.v_rest)
    return net


def _cell(net):
    return int(next(c for c in np.flatnonzero(~net.is_graded) if net.ptr[c + 1] > net.ptr[c]))


def test_no_input_from_the_brain_can_make_a_sense_cell_fire():
    fired = []
    for far in (False, True):
        net = _net()
        cell = _cell(net)
        if far:
            net.set_far_end([cell])
        total = 0
        for _ in range(100):
            net.g_spike[cell] = 500.0
            total += int(net.step(1)[cell])
        fired.append(total)
    assert fired[0] > 0 and fired[1] == 0


def test_inhibition_leaves_its_firing_alone_and_turns_its_release_down():
    net = _net()
    cell = _cell(net)
    net.set_far_end([cell])
    free = _net()
    for n in (net, free):
        n.weight.fill(0.0)
        n.add_drive([cell], 40.0)
    to_mv = float(net.coupling / net.one_minus_av)
    leak_equal = -(float(net.v_rest) - E_INH_MV) / to_mv  # conductance equal to the leak: half the release
    spikes = [0, 0]
    for _ in range(200):
        net.g_spike_inh[cell] = leak_equal / float(net.alpha_g)
        spikes[0] += int(net.step(1)[cell])
        spikes[1] += int(free.step(1)[cell])
    assert spikes[0] == spikes[1] > 0
    assert net.release_sent[cell] == pytest.approx(0.5, abs=1e-3)


def test_compiled_and_numpy_paths_agree():
    nets = [_net(seed=3) for _ in range(2)]
    nets[0].use_kernels, nets[1].use_kernels = True, False
    for net in nets:
        net.set_far_end(np.flatnonzero(~net.is_graded)[::3])
        net.set_fatigue(depression=(0.75, 50.0))
        net.add_drive(np.arange(0, net.n, 2), 40.0)
    counts = [net.step(200) for net in nets]
    assert counts[0].sum() > 0 and np.array_equal(*counts) and np.array_equal(nets[0].v, nets[1].v)


def test_without_far_ends_nothing_changes():
    nets = [_net(seed=3) for _ in range(2)]
    nets[1].set_far_end([])
    for net in nets:
        net.add_drive(np.arange(0, net.n, 2), 40.0)
    assert np.array_equal(nets[0].step(200), nets[1].step(200)) and np.array_equal(nets[0].v, nets[1].v)


def test_cut_synapses_pass_nothing_and_come_back():
    net = _net()
    before, edges = net.weight.copy(), np.flatnonzero(net.weight)[:5]
    net.cut(edges)
    net.set_contact_gain(net.params.contact_gain)
    assert not net.weight[edges].any() and np.count_nonzero(net.weight != before) == 5
    net.cut([])
    assert np.array_equal(net.weight, before)


def test_needs_inhibition_as_a_conductance():
    with pytest.raises(ValueError):
        _net(e_inh=None).set_far_end([0])
