"""The fly's home: one persistent MaleCNS individual living in a terrarium.

  .venv/bin/python -m sim3d.home            then open http://127.0.0.1:8766/

Each 40 ms window, the body moves under the last neural command while the brain
computes the next one from what the receptors sensed at the window's start. So
brain and body share one clock, with one window (40 ms) of sensorimotor delay.
The simulation runs slower than real time; the page shows how much.

The brain decides whether to walk, turn or back up (identified descending
neurons). The leg movements themselves are FlyGym's walking controller
(ENGINEERED), because the neural leg rhythm does not coordinate legs yet.
Learning is off here: the food is not used as a reward signal.
The individual is saved every 15 seconds, when paused and when the program stops.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from flybrain.neurons import E_INH_MV, WSYN_MV
from organism.body import Pose
from organism.living_state import load_living_state, save_living_state
from organism.senses import LEGS, HomeSensation, IdentifiedSenses
from worlds.home import DROP_RADIUS, SPAWN, home

ROOT = Path(__file__).resolve().parent
INDIVIDUAL = ROOT.parent / "individuals" / "home_fly"
WINDOW_TICKS = 40  # 1 ms neural ticks
DROP_WINDOWS = 50  # a sugar drop is held for 2 s of the fly's time
# Front end of the folded proboscis in the frame of the haustellum's body, mm.
MOUTH_TIP = (0.30, 0.0, -0.15)
CHUNKS = 20  # body states published per window
AUTOSAVE_S = 15.0
# Stand-in for optogenetic activation of DNp09. ENGINEERED. It competes with the inhibition
# those cells receive: 40 mV does nothing and 100 mV drives only the right cell
# (data/inhibition_limit.json).
STIM_CURRENT = 200.0
STIM_TYPE = "DNp09"
WALK_TYPES = ("DNp09", "DNg100", "DNg97")
READOUTS = {
    "walk": WALK_TYPES,
    "back up": ("MDN",),
    "turn": ("DNa02",),
    "escape": ("DNp01",),
    "extend mouth": ("MN9",),
}


class _Senses:
    """Gives SensorimotorLoop the identified receptors in place of the coarse channel pools."""

    def __init__(self, identified: IdentifiedSenses):
        self.identified = identified

    def apply(self, net, observation) -> None:
        self.identified.apply(net, observation.home)


class HomeRuntime:
    def __init__(self, directory: Path = INDIVIDUAL, connectome: str = "malecns", log=print, e_inh: float | None = E_INH_MV,
                 contact_gain: float = WSYN_MV):
        from organism.fly import VirtualFly

        self.dir, self.log = Path(directory), log
        if not self.dir.exists():
            # Birth writes many files, so do it beside the final place and rename when complete.
            egg = self.dir.with_name(self.dir.name + ".hatching")
            if egg.exists():
                shutil.rmtree(egg)  # left by an interrupted birth; never lived
            VirtualFly.birth(self.dir.name, connectome=connectome, directory=egg)
            os.rename(egg, self.dir)
        self.fly = VirtualFly.load(self.dir)
        self.state_file = self.dir / "living_state.npz"
        place = load_living_state(self.fly, self.state_file) if self.state_file.exists() else {}
        # Inhibition that levels off, and the strength of the synapses (ASSUMPTIONS.md).
        # A fly that lived with other values changes here, on record.
        net = self.fly.net
        before = {"e_inh_mV": place.get("e_inh_mV", net.params.e_inh), "contact_gain_mV": place.get("contact_gain_mV", net.params.contact_gain)}
        now = {"e_inh_mV": e_inh, "contact_gain_mV": contact_gain}
        net.set_inhibitory_reversal(e_inh)
        if net.params.contact_gain != contact_gain:
            net.set_contact_gain(contact_gain)
        changed = {k: {"from": before[k], "to": now[k]} for k in now if before[k] != now[k]}
        if changed:
            self.fly.log_life("physiology_changed", {**changed, "age_ms": net.sim_ms})
        self.world = home()
        self.world.food_xy = tuple(place.get("food_xy", self.world.food_xy))
        self.world.daylight = float(place.get("daylight", 1.0))
        x, y, heading = place.get("pose", (SPAWN[0], SPAWN[1], 0.4))
        # It wakes standing, so its legs need room: inside the twig they would throw it on its back.
        x, y = self.world.free_spot(x, y)
        self.fly.inhabit(self.world, physics=True, spawn=Pose(x, y, SPAWN[2], heading), brain_ticks=WINDOW_TICKS)
        self._standing, self._standing_heading = self.fly.body.sim.mj_data.qpos.copy(), heading
        g = self.fly.connectome
        self.senses = IdentifiedSenses.from_annotations(g.neuron_ids)
        self.fly.loop.senses = _Senses(self.senses)
        types = g.cell_type.astype(str)
        side = np.array([str(s).upper()[:1] for s in g.side])
        self.readout = {k: np.flatnonzero(np.isin(types, v)) for k, v in READOUTS.items()}
        self.readout["turn left"], self.readout["turn right"] = (
            self.readout["turn"][side[self.readout["turn"]] == s] for s in "LR")
        self.stim_cells = np.flatnonzero(types == STIM_TYPE)
        inner = self.fly.body.inner
        names = inner.body_names
        self._tarsi = [names.index(f"{leg}_tarsus5") for leg in LEGS]
        self._antennae = [names.index(f"{s}_funiculus") for s in "lr"]
        self._leg_dofs = [[i for i, n in enumerate(inner.joint_names) if f"{leg}_" in n] for leg in LEGS]
        self._leg_order = [inner.leg_names.index(leg) for leg in LEGS]
        self._layout = self._brain_layout()
        self.fly.bridge._ensure_incoming()  # once, before the first window rather than during it
        self.paused, self.running = False, True
        self.stim_windows = self.touch_windows = self.drop_windows = 0
        self.wall_per_window = 0.3
        self.window = 0
        self.command = None
        self.sensation = HomeSensation()
        self.neural = {"rates": {}, "fired": [], "spikes": 0, "active": 0}
        self.latest: dict = {"ok": False}
        self._t_saved = time.monotonic()
        self._save_request = threading.Event()
        self._drop_request = threading.Event()
        self._turn_request = threading.Event()
        self._saved_window = 0
        self.thread = threading.Thread(target=self._live, name="fly", daemon=True)

    # ------------------------------------------------------------------ body -> receptors
    def mouth_tip(self) -> np.ndarray:
        """Where the end of the mouth is now, mm."""
        t = next(b for b in self.fly.body.inner.body_transforms() if b.segment.endswith("c_haustellum"))
        w, *v = t.quat_wxyz
        p, v = np.asarray(MOUTH_TIP), np.asarray(v, dtype=float)
        return np.asarray(t.pos_mm, dtype=float) + p + 2.0 * np.cross(v, np.cross(v, p) + w * p)

    def on_its_back(self) -> bool:
        t = next(b for b in self.fly.body.inner.body_transforms() if b.segment.endswith("c_thorax"))
        _, x, y, _ = t.quat_wxyz
        return bool(1.0 - 2.0 * (x * x + y * y) < 0.0)  # the thorax's own "up" points down

    def turn_over(self) -> None:
        """A person sets the fly back on its feet at the nearest free spot, facing into the room.

        The model has no righting reflex, and walking into glass or stone can tip it over.
        """
        import mujoco

        sim, p = self.fly.body.sim, self.fly.body.pose
        free = next(j for j in range(sim.mj_model.njnt) if sim.mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
        at = int(sim.mj_model.jnt_qposadr[free])
        sim.mj_data.qpos[:] = self._standing
        x, y = self.world.free_spot(p.x_mm, p.y_mm)
        turn = np.arctan2(self.world.depth_mm / 2 - y, self.world.width_mm / 2 - x) - self._standing_heading
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, np.array([np.cos(turn / 2), 0.0, 0.0, np.sin(turn / 2)]), self._standing[at + 3:at + 7])
        sim.mj_data.qpos[at:at + 2], sim.mj_data.qpos[at + 3:at + 7] = (x, y), quat
        sim.mj_data.qvel[:] = 0.0
        mujoco.mj_forward(sim.mj_model, sim.mj_data)
        self.fly.log_life("turned_over_by_hand", {"age_ms": self.fly.net.sim_ms})

    def offer_drop(self) -> None:
        """Hold a drop just under and in front of the mouth, touching it. It does not follow the fly."""
        yaw = self.fly.body.pose.heading_rad
        reach = 0.7 * DROP_RADIUS
        self.world.hold_drop(self.mouth_tip() + (reach * np.cos(yaw), reach * np.sin(yaw), -reach))
        self.drop_windows = DROP_WINDOWS

    def withdraw_drop(self) -> None:
        self.world.hold_drop(None)
        self.drop_windows = 0

    def sense(self):
        body, w = self.fly.body, self.world
        obs = body.sense(w)
        prop = body.inner.proprioception()
        pos = np.asarray(body.sim.get_body_positions(body.name), dtype=np.float64)
        contact = np.clip(np.asarray(prop.contact_found, dtype=float)[self._leg_order], 0.0, 1.0)
        taste = [float(c > 0 and w.on_food(*pos[i])) for c, i in zip(contact, self._tarsi)]
        smell = tuple(w.smell_at(*pos[i][:2]) for i in self._antennae)
        speed = [float(np.mean(np.abs(prop.joint_velocities[d]))) if d else 0.0 for d in self._leg_dofs]
        poked = self.touch_windows > 0
        obs.home = HomeSensation(
            light=(obs.left_eye * w.daylight, obs.right_eye * w.daylight), smell=smell, taste=tuple(taste),
            mouth=(float(w.sugar_at(*self.mouth_tip())),),
            touch=tuple(1.0 if poked else 0.4 * c for c in contact),
            stretch=tuple(0.3 + 0.7 * float(np.tanh(v / 10.0)) for v in speed))
        return obs

    # ------------------------------------------------------------------ receptors -> brain -> command
    def think(self, obs, stimulate: bool):
        fly = self.fly
        extra = [(self.stim_cells, STIM_CURRENT, "experiment.user_activation")] if stimulate else None
        fly.loop.infer_command(obs, extra_drive=extra)
        cmd, counts = fly.bridge.last_command, fly.net.counts
        dt = WINDOW_TICKS * fly.net.params.dt / 1000.0
        rates = {k: round(float(counts[i].mean()) / dt, 1) if i.size else None for k, i in self.readout.items()}
        s = obs.home
        eating = float(s.mouth[0] > 0 and (rates["extend mouth"] or 0.0) > 1.0)
        fly.physiology.step(dt, walking=cmd.mode in {"walk", "reverse"}, contact=float(self.touch_windows > 0),
                            odor=float(np.mean(s.smell)), vision=float(np.mean(s.light)), feeding=eating)
        neural = {"rates": rates, "fired": np.flatnonzero(counts[self._shown] > 0).tolist(),
                  "spikes": int(counts.sum()), "active": int((counts > 0).sum()), "eating": bool(eating)}
        return cmd, neural

    def _live(self) -> None:
        body = self.fly.body
        steps = int(round(WINDOW_TICKS * self.fly.net.params.dt / 1000.0 / float(body.sim.timestep))) // CHUNKS
        with ThreadPoolExecutor(1, thread_name_prefix="brain") as brain:
            obs = self.sense()
            while self.running:
                if self.paused:
                    if self.window != self._saved_window or self._save_request.is_set():
                        self.save()
                    self._publish()
                    time.sleep(0.05)
                    continue
                t0 = time.perf_counter()
                if self._turn_request.is_set():
                    self._turn_request.clear()
                    if self.on_its_back():
                        self.turn_over()
                        obs = self.sense()
                if self._drop_request.is_set():
                    self._drop_request.clear()
                    self.withdraw_drop() if self.drop_windows > 0 else self.offer_drop()
                    obs = self.sense()
                stimulate = self.stim_windows > 0
                self.sensation = obs.home
                thinking = brain.submit(self.think, obs, stimulate)
                if self.command is not None:
                    body.apply_descending(self.command)
                for c in range(CHUNKS):
                    for _ in range(steps):
                        body.step_physics()
                    self._publish()
                    ahead = t0 + self.wall_per_window * (c + 1) / CHUNKS - time.perf_counter()
                    if ahead > 0 and not thinking.done():
                        time.sleep(ahead)
                self.command, self.neural = thinking.result()
                self.stim_windows = max(0, self.stim_windows - 1)
                self.touch_windows = max(0, self.touch_windows - 1)
                if self.drop_windows > 0:
                    self.drop_windows -= 1
                    if self.drop_windows == 0:
                        self.withdraw_drop()
                self.window += 1
                obs = self.sense()
                self.wall_per_window += 0.1 * (time.perf_counter() - t0 - self.wall_per_window)
                if self.window == 1 or self._save_request.is_set() or time.monotonic() - self._t_saved > AUTOSAVE_S:
                    self.save()
        self.save()

    # ------------------------------------------------------------------ persistence
    def save(self) -> None:
        p = self.fly.body.pose
        save_living_state(self.fly, self.state_file, {
            "pose": [p.x_mm, p.y_mm, p.heading_rad], "food_xy": list(self.world.food_xy), "daylight": self.world.daylight,
            "e_inh_mV": self.fly.net.params.e_inh, "contact_gain_mV": self.fly.net.params.contact_gain})
        self._t_saved, self._saved_window = time.monotonic(), self.window
        self._save_request.clear()

    def stop(self) -> None:
        self.running = False
        self.thread.join(timeout=120)

    # ------------------------------------------------------------------ viewer
    def _brain_layout(self) -> dict:
        from organism.activity import BrainDisplay

        d = BrainDisplay.from_fly(self.fly, require_soma=self.fly.connectome.n > 10_000)
        self._shown = np.asarray(d.indices)
        lay = d.layout()
        return {k: [round(float(v), 3) for v in lay[k]] for k in "xyz"} | {
            "neurons": self.fly.connectome.n, "shown": int(self._shown.size), "coords": lay["coords_source"]}

    def _publish(self) -> None:
        inner, fly = self.fly.body.inner, self.fly
        bodies = [{"s": t.segment, "p": np.round(t.pos_mm, 4).tolist(), "q": np.round(t.quat_wxyz, 5).tolist()}
                  for t in inner.body_transforms()]
        st = fly.physiology.state
        self.latest = {
            "ok": True, "window": self.window, "paused": self.paused, "age_s": round(fly.net.sim_ms / 1000.0, 2),
            "speed": round(WINDOW_TICKS / 1000.0 / max(self.wall_per_window, 1e-3), 3), "bodies": bodies,
            "mode": self.command.mode if self.command is not None else "rest",
            "stimulated": self.stim_windows > 0, "touched": self.touch_windows > 0, "senses": self.sensation.as_dict(),
            "neural": self.neural, "hunger": round(st.hunger, 3), "fatigue": round(st.fatigue, 3),
            "food": list(self.world.food_xy), "daylight": self.world.daylight, "drop": self.world.drop,
            "on_its_back": self.on_its_back(),
        }

    def act(self, body: dict) -> dict:
        """Things a person can do to the fly's surroundings, plus one labelled brain experiment."""
        kind = body.get("action")
        if kind == "food":
            self.world.move_food(float(body["x"]), float(body["y"]))
            self._save_request.set()
        elif kind == "light":
            self.world.set_daylight(float(body["level"]))
            self._save_request.set()
        elif kind == "touch":
            self.touch_windows = 4
        elif kind == "sugar":
            # Handed to the fly's own thread, which owns the physics scene.
            self._drop_request.set()
        elif kind == "turn over":
            self._turn_request.set()
        elif kind == "stimulate":
            self.stim_windows = 50 if self.stim_windows == 0 else 0  # 2 s of the fly's time, or stop
        elif kind == "pause":
            self.paused = bool(body.get("paused"))
        elif kind == "save":
            self._save_request.set()
        else:
            return {"ok": False, "error": f"unknown action {kind!r}"}
        return {"ok": True}


def make_handler(state: dict):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(ROOT), **k)

        def log_message(self, *a):
            return

        def end_headers(self):
            if self.path.split("?", 1)[0].endswith((".js", ".html", ".css")):
                self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _json(self, code, payload):
            raw = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            path, home_ = urlparse(self.path).path, state.get("home")
            if path == "/":
                self.path = "/home.html"
            elif path == "/api/home":
                return self._json(200, home_.latest if home_ else {"ok": False, "error": state.get("error")})
            elif path == "/api/home/layout":
                if home_ is None:
                    return self._json(200, {"ok": False, "error": state.get("error")})  # still waking
                return self._json(200, {"ok": True, "world": home_.world.layout(), "brain": home_._layout,
                                        "senses": home_.senses.counts(), "name": home_.dir.name})
            return super().do_GET()

        def do_POST(self):
            home_ = state.get("home")
            # Only this page may act on the fly, not other sites open in the browser.
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return self._json(403, {"ok": False, "error": "wrong origin"})
            if urlparse(self.path).path != "/api/home/act" or home_ is None:
                return self._json(404, {"ok": False})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            try:
                out = home_.act(body)
            except (KeyError, TypeError, ValueError) as exc:
                out = {"ok": False, "error": str(exc)}
            return self._json(200 if out["ok"] else 400, out)

    return Handler


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--individual", type=Path, default=INDIVIDUAL)
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = p.parse_args(argv)
    state: dict = {}
    url = f"http://127.0.0.1:{a.port}/"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(state))
    except OSError as exc:
        # Never run a second copy: two processes would overwrite the same individual.
        print(f"[home] port {a.port} is in use ({exc.strerror}); the fly may already be awake at {url}", flush=True)
        if a.open:
            webbrowser.open(url)
        return 1
    for sig in (signal.SIGTERM, signal.SIGHUP):  # SIGHUP: the Terminal window was closed
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    def hatch():
        try:
            rt = HomeRuntime(a.individual)
            rt.thread.start()
            state["home"] = rt
            print(f"[home] {rt.dir.name} is awake at {url}", flush=True)
        except Exception as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"
            print("[home] failed:", state["error"], flush=True)

    threading.Thread(target=hatch, daemon=True).start()
    if a.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if state.get("home"):
            state["home"].stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
