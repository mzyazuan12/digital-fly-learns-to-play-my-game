"""Backward commands must move the body backward; compiled delivery must equal the NumPy loops."""

import numpy as np
import pytest

from flybrain import kernels
from flybrain.network import LIFParams, MixedDynamicsNetwork
from organism.body import Pose, flygym_available
from organism.bridge import MotorCommand
from organism.toy import locomotor_connectome


def _displacement(mode: str) -> float:
    from organism.physics import build_flygym_body

    body = build_flygym_body(spawn=Pose(z_mm=0.6))
    body.apply_descending(MotorCommand(1.0, 1.0, mode, 0.0, 0.0, 0.0, ()))
    start = body.pose
    for _ in range(4000):
        body.step_physics()
    end = body.pose
    return (end.x_mm - start.x_mm) * np.cos(start.heading_rad) + (end.y_mm - start.y_mm) * np.sin(start.heading_rad)


@pytest.mark.physics
@pytest.mark.skipif(not flygym_available(), reason="FlyGym not installed")
def test_reverse_walks_backward_and_walk_walks_forward():
    assert _displacement("walk") > 1.0
    assert _displacement("reverse") < -0.3


@pytest.mark.skipif(not kernels.AVAILABLE, reason="numba not installed")
def test_compiled_delivery_is_bit_identical():
    nets = []
    for use in (True, False):
        g = locomotor_connectome(seed=3)
        net = MixedDynamicsNetwork(g, LIFParams(dt=1.0), seed=3)
        net.use_kernels = use
        net.is_graded[::3] = True  # both delivery paths
        net.lesion(np.array([1, 4]))
        net.add_drive(np.arange(0, g.n, 2), 40.0)
        nets.append(net)
    for _ in range(5):
        a, b = nets[0].step(40), nets[1].step(40)
        assert np.array_equal(a, b)
        assert np.array_equal(nets[0].v, nets[1].v) and np.array_equal(nets[0].g, nets[1].g)
    assert nets[0].total_spikes > 0 and nets[0].last_n_graded_deliveries > 0


def test_edges_by_target_equals_stable_argsort():
    post = np.random.default_rng(0).integers(0, 50, 5000).astype(np.uint32)
    ptr, order = kernels.edges_by_target(post, 60)
    assert np.array_equal(order, np.argsort(post, kind="stable"))
    assert all(np.all(post[order[ptr[t]:ptr[t + 1]]] == t) for t in range(60)) and ptr[-1] == post.size
