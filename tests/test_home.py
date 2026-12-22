"""The home: real senses, objects in physics, and a fly that survives being interrupted."""

import numpy as np
import pytest

from organism.body import Pose, flygym_available
from organism.fly import VirtualFly
from organism.living_state import load_living_state, save_living_state
from organism.senses import ANNOTATIONS, LEGS, HomeSensation, IdentifiedSenses
from worlds.home import CLEARANCE_MM, DROP_RADIUS, FOOD_RADIUS, SPAWN, TWIG, home


def _drive(fly, windows):
    for _ in range(windows):
        fly.net.clear_drive()
        fly.net.add_drive(np.arange(0, fly.net.n, 3), 30.0)
        counts = fly.net.step(10)
        fly.bridge.read(counts, 0.01, graded_output=fly.net.graded_output, net=fly.net)
        fly.physiology.step(0.01, walking=False, contact=0.0, odor=0.2, vision=0.5, feeding=0.0)


def test_interrupted_life_continues_exactly(tmp_path):
    fly = VirtualFly.birth("t", seed=4, directory=tmp_path / "t")
    _drive(fly, 13)
    save_living_state(fly, tmp_path / "s.npz", {"pose": [1, 2, 3]})
    again = VirtualFly.load(tmp_path / "t")
    assert load_living_state(again, tmp_path / "s.npz") == {"pose": [1, 2, 3]}
    _drive(fly, 20)
    _drive(again, 20)
    assert fly.net.total_spikes == again.net.total_spikes > 0
    assert np.array_equal(fly.net.v, again.net.v) and fly.net.sim_ms == again.net.sim_ms
    assert fly.physiology.state.snapshot() == again.physiology.state.snapshot()


def test_failed_save_keeps_the_previous_state(tmp_path, monkeypatch):
    fly = VirtualFly.birth("t", seed=4, directory=tmp_path / "t")
    save_living_state(fly, tmp_path / "s.npz", {"n": 1})
    monkeypatch.setattr("organism.living_state.os.replace", lambda *a: (_ for _ in ()).throw(OSError("killed")))
    with pytest.raises(OSError):
        save_living_state(fly, tmp_path / "s.npz", {"n": 2})
    assert load_living_state(fly, tmp_path / "s.npz") == {"n": 1}


def test_state_of_another_fly_is_refused(tmp_path):
    a = VirtualFly.birth("a", seed=1, directory=tmp_path / "a")
    b = VirtualFly.birth("b", seed=1, directory=tmp_path / "b")
    save_living_state(a, tmp_path / "s.npz")
    with pytest.raises(ValueError):
        load_living_state(b, tmp_path / "s.npz")


def test_smell_and_taste_follow_the_food():
    w = home()
    x, y = w.food_xy
    assert w.on_food(x, y, 0.1) and not w.on_food(x + FOOD_RADIUS + 1, y, 0.1) and not w.on_food(x, y, 3.0)
    assert w.smell_at(x, y) == 1.0 > w.smell_at(x + 15, y) > w.smell_at(x + 30, y) > 0
    w.move_food(-50, 500)
    assert 0 < w.food_xy[0] < w.width_mm and 0 < w.food_xy[1] < w.depth_mm


@pytest.mark.skipif(not ANNOTATIONS.exists(), reason="MaleCNS annotations not downloaded")
def test_senses_use_labelled_disjoint_cells():
    import pandas as pd

    d = pd.read_feather(ANNOTATIONS, columns=["bodyId", "class", "type"])
    s = IdentifiedSenses.from_annotations(d["bodyId"].to_numpy())
    every = np.concatenate(list(s.groups.values()))
    assert np.unique(every).size == every.size and all(v.size > 20 for v in s.groups.values())
    assert set(d["type"].iloc[s.groups["mouth"]]) == {"LB3b", "LB3c"} and s.groups["mouth"].size == 34
    assert set(d["class"].iloc[s.groups["taste.lf"]]) == {"gustatory"}
    assert set(d["type"].iloc[s.groups["sight.l"]]) == {"R1-R6"}

    class Net:
        def __init__(self):
            self.driven = {}

        def clear_drive(self):
            self.driven = {}

        def add_drive(self, idx, current, source):
            self.driven[source] = current

    net = Net()
    s.apply(net, HomeSensation(taste=(1, 0, 0, 0, 0, 0)))
    assert set(net.driven) == {f"sense.taste.{LEGS[0]}"}
    s.apply(net, HomeSensation(mouth=(1.0,)))
    assert net.driven == {"sense.mouth": s.gains.mouth}
    # A weak smell reaches threshold instead of being lost; full strength is the stated gain.
    s.apply(net, HomeSensation(smell=(0.1, 1.0)))
    assert 7.0 < net.driven["sense.smell.l"] < net.driven["sense.smell.r"] == s.gains.smell


@pytest.mark.physics
@pytest.mark.skipif(not flygym_available(), reason="FlyGym not installed")
def test_glass_stops_a_walking_fly():
    from organism.bridge import MotorCommand
    from organism.physics import build_flygym_body

    w = home()
    body = build_flygym_body(spawn=Pose(w.width_mm - 6.0, SPAWN[1], SPAWN[2], 0.0), world=w)
    body.apply_descending(MotorCommand(1.0, 1.0, "walk", 0.0, 0.0, 0.0, ()))
    for _ in range(9000):
        body.step_physics()
    assert w.width_mm - 6.0 < body.pose.x_mm < w.width_mm


def test_the_mouth_tastes_only_what_it_touches():
    w = home()
    mouth = (40.0, 30.0, 0.65)
    assert not w.sugar_at(*mouth)
    w.move_food(*mouth[:2])
    assert not w.sugar_at(*mouth) and w.sugar_at(40.0, 30.0, 0.05)  # food on the floor below is out of reach
    w.hold_drop((40.2, 30.0, 0.45))
    assert w.sugar_at(*mouth) and not w.sugar_at(40.0 - 3 * DROP_RADIUS, 30.0, 0.65)
    w.hold_drop(None)
    assert not w.sugar_at(*mouth)


def test_free_spot_keeps_clear_of_everything_and_stays_put_when_it_can():
    w = home()
    assert w.free_spot(*SPAWN[:2]) == SPAWN[:2]
    (ax, ay, _), (bx, by, _), r = TWIG
    for start in ((40.8, 51.3), (71.0, 13.0), (0.0, 0.0), (90.0, 64.0)):
        x, y = w.free_spot(*start)
        k = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
        assert np.hypot(x - ax - k * (bx - ax), y - ay - k * (by - ay)) >= CLEARANCE_MM + r
        assert CLEARANCE_MM <= x <= w.width_mm - CLEARANCE_MM and CLEARANCE_MM <= y <= w.depth_mm - CLEARANCE_MM


@pytest.mark.physics
@pytest.mark.skipif(not flygym_available(), reason="FlyGym not installed")
def test_a_fly_saved_beside_the_twig_wakes_standing():
    from organism.physics import build_flygym_body

    w = home()
    x, y = w.free_spot(40.805, 51.309)  # legs inside the twig here put it on its back
    body = build_flygym_body(spawn=Pose(x, y, SPAWN[2], -0.453), world=w)
    for _ in range(3000):
        body.step_physics()
    _, qx, qy, _ = next(t for t in body.inner.body_transforms() if t.segment.endswith("c_thorax")).quat_wxyz
    assert 1 - 2 * (qx * qx + qy * qy) > 0.95
