"""Sparse mixed dynamics on a fixed MaleCNS topology.

Connectivity is biological. Dynamics are an engineering model.

Weights are factored so learning cannot overwrite anatomy:

    effective_weight =
        anatomical_weight
        * functional_gain               # physiology/model; not learned
        * plastic_factor                # 1 + plastic_component; learned
        * synaptic_effect_sign          # transmitter/effect assumption
        * contact_gain                  # model/calibration

plastic_factor is clipped strictly positive so experience cannot reverse
synaptic_effect_sign. Sign-changing plasticity would be a separate
explicit mechanism, not a negative multiplier.

Two propagation paths. Event-driven spike delivery is not enough:

    SPIKING  membrane → threshold → spike → delayed synaptic events
    GRADED   membrane → analog graded_release → synapses every tick

A graded cell that never sets spiked=True must still influence downstream
cells. Membership is is_graded & ~silent, not a 'live/spiking' mask.
Output amount is graded_transfer(V), not whether the cell was included.

Each tick:

    decay spike kernel / zero this tick's graded current
    deliver due spike events
    compute current graded_release(V)
    deliver current graded_release
    integrate membranes
    detect new spikes
    schedule their future spike events

Graded current is recomputed, never accumulated onto the decaying spike
kernel. Graded output is analog_output / graded_release, not a firing rate.

Injected current is tagged by source so spontaneous activity is inspectable.

Optional inhibitory reversal (LIFParams.e_inh). By default a synapse adds
current, so inhibition can pull a membrane arbitrarily far below rest. With
e_inh set, inhibitory input is a conductance that pulls towards e_inh and no
further. Its size is set so that weak inhibition at rest has the published
effect; only strong or off-rest inhibition changes. Excitation is unchanged.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from flybrain import kernels
from flybrain.loader import Connectome
from flybrain.neuron_model import NeuronKind, NeuronModelTable, ParameterProvenance, assign_neuron_models
from flybrain.neurons import LIFParams, SHIU_LIF_SANITY_MODEL, shiu_coupling

# Learning may scale a synapse, not invert it. Sign stays with synaptic_effect_sign.
MIN_PLASTIC_FACTOR = 0.05
MAX_PLASTIC_FACTOR = 5.0
if MIN_PLASTIC_FACTOR <= 0:
    raise RuntimeError(
        "MIN_PLASTIC_FACTOR must be > 0 so plasticity cannot reverse synaptic_effect_sign"
    )
# mV of depolarization that saturates analog release. ASSUMED squash, not a rate.
GRADED_RELEASE_SCALE_MV = 4.0
GRADED_RELEASE_EPS = 1e-3


class MixedDynamicsNetwork:
    def __init__(
        self,
        connectome: Connectome,
        params: LIFParams | None = None,
        seed: int = 0,
        models: NeuronModelTable | None = None,
    ):
        self.connectome = connectome
        # Compiled delivery gives the same state as the NumPy loops, only faster.
        self.use_kernels = kernels.AVAILABLE
        self.params = params or LIFParams()
        self.rng = np.random.default_rng(seed)
        self.models = models or assign_neuron_models(connectome)
        n = connectome.n
        p = self.params
        self.n = n
        self.ptr = connectome.pre_ptr
        # Same bytes read as int32 (neuron indices are far below 2^31), not another 100 MB copy.
        post = connectome.post
        self.post = post.view(np.int32) if post.dtype == np.uint32 else post.astype(np.int32, copy=False)
        self.anatomical = connectome.anatomical.astype(np.float32)
        # Postsynaptic effect assumption. Not the same as neurotransmitter identity.
        self.synaptic_effect_sign = connectome.sign
        self.edge_sign = self.synaptic_effect_sign
        # Physiological efficacy. Not overwritten by learning.
        self.functional_gain = np.ones(connectome.n_edges, dtype=np.float32)
        # Associative / experience-dependent delta. Anatomical weights stay frozen.
        # plastic_factor = 1 + plastic_component (starts at 1.0).
        self.plastic_component = np.zeros(connectome.n_edges, dtype=np.float32)
        self.is_graded = self.models.graded_mask().astype(bool)
        self.silent = np.zeros(n, dtype=bool)
        self.kind_provenance = self.models.provenance
        self.weight = np.empty(connectome.n_edges, dtype=np.float32)
        # Off by default, as in the published model. See set_fatigue and set_slow_transmitters.
        self.no_fast_output = np.empty(0, dtype=np.int64)
        self.cut_synapses = np.empty(0, dtype=np.int64)  # edges that pass no current, see cut
        self.far_end = np.zeros(n, dtype=bool)  # cells whose spikes start away from their synapses, see set_far_end
        self.depression: tuple[float, float] | None = None
        self.adaptation: tuple[float, float] | None = None
        self.tires = np.ones(n, dtype=bool)
        self.release_left = np.ones(n, dtype=np.float32)  # synaptic strength a cell has left, 1 = rested
        self.release_sent = np.ones(n, dtype=np.float32)  # what its spike in flight carries
        self.adapt = np.zeros(n, dtype=np.float32)  # mV below rest, from its own recent spikes
        self._rebuild_weights()
        # Birth scatter. ASSUMED. ±1.5 mV is well below (v_th − v_rest) = 7 mV,
        # so this desynchronizes the network; it is not a walk initiator.
        self.v_init_noise_std = 1.5
        self.v_init_noise_provenance = ParameterProvenance.ASSUMED.value
        self.v = (
            np.float32(p.v_rest)
            + np.float32(self.v_init_noise_std) * self.rng.standard_normal(n).astype(np.float32)
        )
        # Spike kernel decays (tau_g). Graded current is this tick only.
        self.g_spike = np.zeros(n, dtype=np.float32)
        self.g_graded = np.zeros(n, dtype=np.float32)
        self.g = np.zeros(n, dtype=np.float32)
        # Inhibitory part, kept apart only when p.e_inh is set; g_spike and g_graded then hold
        # the excitatory part. g is always the summed synaptic input.
        self.g_spike_inh = np.zeros(n, dtype=np.float32)
        self.g_graded_inh = np.zeros(n, dtype=np.float32)
        self.drive = np.zeros(n, dtype=np.float32)
        self.refractory = np.zeros(n, dtype=np.int16)
        self.delay_slots = p.delay_slots
        self.queue_len = self.delay_slots + 1
        self.queue: list[list[int]] = [[] for _ in range(self.queue_len)]
        self.cursor = 0
        self.counts = np.zeros(n, dtype=np.int32)
        self.total_spikes = 0
        self.sim_ms = 0.0
        self.alpha_v = np.float32(math.exp(-p.dt / p.tau_m))
        self.alpha_g = np.float32(math.exp(-p.dt / p.tau_g))
        self.coupling = np.float32(shiu_coupling(p))
        self.v_rest = np.float32(p.v_rest)
        self.v_th = np.float32(p.v_threshold)
        self.ref_steps = p.refractory_steps
        self.one_minus_av = np.float32(1.0 - self.alpha_v)
        self.last_spikes = np.zeros(n, dtype=np.bool_)
        self.pre_trace = np.zeros(n, dtype=np.float32)
        self.post_trace = np.zeros(n, dtype=np.float32)
        self.graded_output = np.zeros(n, dtype=np.float32)
        self.drive_sources: dict[str, float] = {}
        self.last_n_spike_events = 0
        self.last_n_graded_deliveries = 0
        self.last_n_graded_considered = 0
        # Small membrane noise. ASSUMED; purpose: documented channel noise,
        # not a hidden walk timer. Inspectable via drive_sources.
        self.intrinsic_noise_std = 0.35
        self.intrinsic_noise_provenance = ParameterProvenance.ASSUMED.value

    @property
    def analog_output(self) -> np.ndarray:
        return self.graded_output

    @property
    def graded_release(self) -> np.ndarray:
        return self.graded_output

    @property
    def baseline_physiological_gain(self) -> np.ndarray:
        return self.functional_gain

    @property
    def plastic_factor(self) -> np.ndarray:
        return np.clip(1.0 + self.plastic_component, MIN_PLASTIC_FACTOR, MAX_PLASTIC_FACTOR)

    @property
    def model_id(self) -> str:
        return getattr(self.params, "model_id", SHIU_LIF_SANITY_MODEL)

    @property
    def efficacy(self) -> np.ndarray:
        """functional_gain x plastic_factor, computed when asked for."""
        return self.functional_gain * self.plastic_factor.astype(np.float32)

    def _rebuild_weights(self) -> None:
        gain = np.float32(self.params.contact_gain)
        lo = np.float32(MIN_PLASTIC_FACTOR - 1.0)
        hi = np.float32(MAX_PLASTIC_FACTOR - 1.0)
        # In blocks: temporaries for all 25.6 million synapses at once would need several 100 MB.
        for start in range(0, self.weight.size, 1 << 20):
            part = slice(start, start + (1 << 20))
            functional, sign = self.functional_gain[part], self.synaptic_effect_sign[part]
            if np.any(functional < 0):
                raise RuntimeError(
                    "functional_gain must be >= 0; it cannot reverse synaptic_effect_sign"
                )
            np.clip(self.plastic_component[part], lo, hi, out=self.plastic_component[part])
            plastic_factor = np.clip(
                1.0 + self.plastic_component[part], MIN_PLASTIC_FACTOR, MAX_PLASTIC_FACTOR
            ).astype(np.float32)
            if not np.all(plastic_factor > 0):
                raise RuntimeError("plastic_factor must stay strictly positive")
            weight = self.anatomical[part] * functional * plastic_factor * sign * gain
            if np.any((weight != 0) & (np.sign(weight) != np.sign(sign))):
                raise RuntimeError("plasticity reversed synaptic_effect_sign")
            self.weight[part] = weight
        for c in self.no_fast_output:
            self.weight[self.ptr[c]:self.ptr[c + 1]] = 0.0
        self.weight[self.cut_synapses] = 0.0

    def reset(self, clear_plasticity: bool = False) -> None:
        p = self.params
        self.v.fill(p.v_rest)
        self.g_spike.fill(0)
        self.g_graded.fill(0)
        self.g_spike_inh.fill(0)
        self.g_graded_inh.fill(0)
        self.g.fill(0)
        self.drive.fill(0)
        self.refractory.fill(0)
        self.queue = [[] for _ in range(self.queue_len)]
        self.cursor = 0
        self.counts.fill(0)
        self.total_spikes = 0
        self.sim_ms = 0.0
        self.last_spikes.fill(False)
        self.pre_trace.fill(0)
        self.post_trace.fill(0)
        self.graded_output.fill(0)
        self.release_left.fill(1)
        self.release_sent.fill(1)
        self.adapt.fill(0)
        self.drive_sources = {}
        self.last_n_spike_events = 0
        self.last_n_graded_deliveries = 0
        self.last_n_graded_considered = 0
        if clear_plasticity:
            self.plastic_component.fill(0.0)
            self._rebuild_weights()

    def lesion(self, indices, silent: bool = True) -> None:
        """Silence identified cells. Restoring them (silent=False) is the control.

        Silencing blocks spikes and synaptic emission. It does not freeze the
        membrane at whatever voltage the last bombardment left behind — restore
        would then be a test of recovery from hyperpolarization, not of the
        pathway. Restored cells return to rest.
        """
        idx = np.asarray(indices, dtype=np.int32)
        if not idx.size:
            return
        self.silent[idx] = bool(silent)
        self.v[idx] = self.v_rest
        self.g_spike[idx] = 0
        self.g_graded[idx] = 0
        self.g_spike_inh[idx] = 0
        self.g_graded_inh[idx] = 0
        self.g[idx] = 0
        self.graded_output[idx] = 0
        self.refractory[idx] = 0

    def inject(self, indices, current: float, source: str = "inject") -> None:
        idx = np.asarray(indices, dtype=np.int32)
        if idx.size:
            self.drive[idx] = np.float32(current)
            self.drive_sources[source] = self.drive_sources.get(source, 0.0) + float(current) * int(idx.size)

    def add_drive(self, indices, current: float, source: str = "unspecified") -> None:
        """Accumulate current without wiping other receptor/modulatory input."""
        idx = np.unique(np.asarray(indices, dtype=np.int32))
        if idx.size and current != 0.0:
            self.drive[idx] += np.float32(current)
            self.drive_sources[source] = self.drive_sources.get(source, 0.0) + float(current) * int(idx.size)

    def note_drive_sources(self, sources: dict[str, float]) -> None:
        for key, value in sources.items():
            self.drive_sources[key] = float(value)

    def clear_drive(self) -> None:
        self.drive.fill(0)
        self.drive_sources = {}

    def step(self, n_steps: int = 1) -> np.ndarray:
        if n_steps < 1:
            raise ValueError("n_steps must be positive")
        self.counts.fill(0)
        for _ in range(n_steps):
            self._tick()
        self.sim_ms += n_steps * self.params.dt
        return self.counts.copy()

    def run_ms(self, duration_ms: float) -> np.ndarray:
        steps = int(round(duration_ms / self.params.dt))
        if steps < 1:
            raise ValueError("Duration too short for dt")
        return self.step(steps)

    def _tick(self) -> None:
        p = self.params
        silent = self.silent
        is_graded = self.is_graded
        # Graded cells are not gated by refractory / 'currently spiking'.
        spiking_integrable = (~silent) & (~is_graded) & (self.refractory == 0)
        graded_integrable = (~silent) & is_graded
        integrable = spiking_integrable | graded_integrable
        if np.any(self.refractory > 0):
            self.refractory[self.refractory > 0] -= 1

        self.g_spike *= self.alpha_g
        self.g_graded.fill(0)
        if p.e_inh is not None:
            self.g_spike_inh *= self.alpha_g
            self.g_graded_inh.fill(0)

        due = self.queue[self.cursor % self.queue_len]
        self.last_n_spike_events = len(due)
        if due:
            self._deliver(due)
            self.queue[self.cursor % self.queue_len] = []

        self._deliver_graded(np.flatnonzero(is_graded))
        np.add(self.g_spike, self.g_graded, out=self.g)
        if p.e_inh is not None:
            self.g += self.g_spike_inh
            self.g += self.g_graded_inh

        if np.any(silent):
            dead = silent
            self.v[dead] = self.v_rest + (self.v[dead] - self.v_rest) * self.alpha_v
        drive = self.drive
        if self.intrinsic_noise_std > 0:
            noise = (
                np.float32(self.intrinsic_noise_std)
                * self.rng.standard_normal(self.n).astype(np.float32)
            )
            drive = drive + noise
            self.drive_sources["intrinsic.membrane_noise"] = float(self.intrinsic_noise_std)
        if self.adaptation is not None:
            self.adapt *= np.float32(math.exp(-p.dt / self.adaptation[1]))
            drive = drive - self.adapt
        if self.depression is not None:
            self.release_left += (np.float32(1.0) - self.release_left) * np.float32(1.0 - math.exp(-p.dt / self.depression[1]))
        # SHIU_LIF_SANITY_MODEL.
        # Current-based LIF expressed entirely in mV/ms.
        # Used for numerical and connectome-integration sanity checks.
        # NOT the Pugliese CPG dynamical model.
        if p.e_inh is None:
            self.v[integrable] = (
                self.v_rest
                + (self.v[integrable] - self.v_rest) * self.alpha_v
                + drive[integrable] * self.one_minus_av
                + self.g[integrable] * self.coupling
            )
        else:
            self._integrate_with_reversal(integrable, drive)

        spiked = np.flatnonzero(spiking_integrable & (self.v > self.v_th)).astype(np.int32)
        self.last_spikes.fill(False)
        if spiked.size:
            self.last_spikes[spiked] = True
            self.counts[spiked] += 1
            self.total_spikes += int(spiked.size)
            self.queue[(self.cursor + self.delay_slots) % self.queue_len].extend(
                spiked.tolist()
            )
            if self._scaled_release:
                # Read when the spike arrives. A cell cannot fire again before that: delay <= refractory time.
                self.release_sent[spiked] = self.release_left[spiked] * self._ending_open(spiked)
            self.v[spiked] = self.v_rest
            self.g[spiked] = 0
            near = spiked[~self.far_end[spiked]]  # a spike does not clear what acts on a distant ending
            self.g_spike[near] = 0
            self.g_graded[near] = 0
            self.g_spike_inh[near] = 0
            self.g_graded_inh[near] = 0
            self.refractory[spiked] = self.ref_steps
            if self.depression is not None:
                tiring = spiked[self.tires[spiked]]
                self.release_left[tiring] *= np.float32(self.depression[0])
            if self.adaptation is not None:
                self.adapt[spiked[self.tires[spiked]]] += np.float32(self.adaptation[0])

        decay = np.float32(math.exp(-p.dt / 20.0))
        self.pre_trace *= decay
        self.post_trace *= decay
        if spiked.size:
            self.pre_trace[spiked] += np.float32(1.0)
            self.post_trace[spiked] += np.float32(1.0)
        analog_cells = np.flatnonzero(graded_integrable)
        if analog_cells.size:
            self.pre_trace[analog_cells] = np.maximum(
                self.pre_trace[analog_cells], self.graded_output[analog_cells]
            )
            self.post_trace[analog_cells] = np.maximum(
                self.post_trace[analog_cells], self.graded_output[analog_cells]
            )
        self.cursor += 1

    def _integrate_with_reversal(self, integrable: np.ndarray, drive: np.ndarray) -> None:
        """One membrane step with inhibition as a conductance towards e_inh.

        x = conductance / leak = (current-based shift at rest, mV) / (v_rest - e_inh).
        Exact for input held over the step, so it is stable for any conductance:

            v_inf = (v_rest + drive + excitation + x e_inh) / (1 + x)
            v    <- v_inf + (v - v_inf) exp(-dt (1 + x) / tau_m)
        """
        p = self.params
        to_mv = self.coupling / self.one_minus_av
        exc = (self.g_spike + self.g_graded)[integrable] * to_mv
        inh = (self.g_spike_inh + self.g_graded_inh)[integrable] * to_mv
        if self.far_end.any():
            distant = self.far_end[integrable]
            exc[distant], inh[distant] = 0.0, 0.0
        e_inh = np.float32(p.e_inh)
        x = -inh / (self.v_rest - e_inh)
        total = np.float32(1.0) + x
        v_inf = (self.v_rest + drive[integrable] + exc + x * e_inh) / total
        self.v[integrable] = v_inf + (self.v[integrable] - v_inf) * np.exp(np.float32(-p.dt / p.tau_m) * total)

    def _ending_open(self, cells: np.ndarray) -> np.ndarray:
        """Share of release that inhibition on a distant ending leaves: 1 / (1 + conductance over leak). 1 for other cells."""
        if not self.far_end.any():
            return np.ones(cells.size, dtype=np.float32)
        inh = (self.g_spike_inh + self.g_graded_inh)[cells] * (self.coupling / self.one_minus_av)
        x = -inh / (self.v_rest - np.float32(self.params.e_inh))
        return np.where(self.far_end[cells], np.float32(1.0) / (np.float32(1.0) + x), np.float32(1.0))

    def _deliver(self, presynaptic: list[int]) -> None:
        g = self.g_spike
        post = self.post
        weight = self.weight
        ptr = self.ptr
        refractory = self.refractory
        silent = self.silent
        if self.use_kernels:
            cells = np.asarray(presynaptic, dtype=np.int64)
            blocked = ((refractory != 0) & ~self.far_end) | silent
            if self._scaled_release:
                g_inh = g if self.params.e_inh is None else self.g_spike_inh
                kernels.deliver_spikes_scaled(cells, self.release_sent[cells], ptr, post, weight, blocked, silent, g, g_inh)
            elif self.params.e_inh is None:
                kernels.deliver_spikes(cells, ptr, post, weight, blocked, silent, g)
            else:
                kernels.deliver_spikes_split(cells, ptr, post, weight, blocked, silent, g, self.g_spike_inh)
            return
        for i in presynaptic:
            if silent[i]:
                continue
            start = int(ptr[i])
            end = int(ptr[i + 1])
            if start == end:
                continue
            targets = post[start:end]
            w = weight[start:end]
            if self._scaled_release:
                w = w * self.release_sent[i]
            live = ((refractory[targets] == 0) | self.far_end[targets]) & (~silent[targets])
            if np.any(live):
                self._add_inputs(g, self.g_spike_inh, targets[live], w[live])

    def _deliver_graded(self, cells: np.ndarray) -> None:
        """Analog synaptic output from nonspiking cells, every tick.

        `cells` is the analog population. Do not pass a live/spiking mask —
        a healthy graded cell is evaluated from V whether or not it spiked.
        Lesioned/silent cells are considered, then emit 0.

        graded_release = clip((V − V_rest) / scale, 0, 1). This is not a
        firing rate. Written into g_graded for this tick only.
        """
        cells = np.asarray(cells, dtype=np.int32)
        self.last_n_graded_considered = int(cells.size)
        self.graded_output.fill(0)
        if not cells.size:
            self.last_n_graded_deliveries = 0
            return
        scale = np.float32(GRADED_RELEASE_SCALE_MV)
        analog = np.clip((self.v[cells] - self.v_rest) / scale, 0.0, 1.0).astype(np.float32)
        analog[self.silent[cells]] = 0.0
        self.graded_output[cells] = analog
        active = analog >= np.float32(GRADED_RELEASE_EPS)
        if not np.any(active):
            self.last_n_graded_deliveries = 0
            return
        cells = cells[active]
        analog = analog[active]
        self.last_n_graded_deliveries = int(cells.size)
        g = self.g_graded
        post = self.post
        weight = self.weight
        ptr = self.ptr
        silent = self.silent
        if self.use_kernels:
            if self.params.e_inh is None:
                kernels.deliver_graded(cells.astype(np.int64), analog, ptr, post, weight, silent, g)
            else:
                kernels.deliver_graded_split(cells.astype(np.int64), analog, ptr, post, weight, silent, g, self.g_graded_inh)
            return
        for i, amp in zip(cells.tolist(), analog.tolist()):
            if silent[i]:
                continue
            start = int(ptr[i])
            end = int(ptr[i + 1])
            if start == end:
                continue
            targets = post[start:end]
            alive = ~silent[targets]
            if np.any(alive):
                self._add_inputs(g, self.g_graded_inh, targets[alive], weight[start:end][alive] * np.float32(amp))

    def _add_inputs(self, g: np.ndarray, g_inh: np.ndarray, targets: np.ndarray, amount: np.ndarray) -> None:
        if self.params.e_inh is None:
            np.add.at(g, targets, amount)
            return
        neg = amount < 0
        np.add.at(g, targets[~neg], amount[~neg])
        np.add.at(g_inh, targets[neg], amount[neg])

    def set_inhibitory_reversal(self, e_inh: float | None) -> None:
        """Switch inhibition between unlimited (None) and limited at e_inh (mV) in a living network.

        Synaptic input already in flight fades with tau_g (5 ms) under its old form.
        """
        old, self.params = self.params, replace(self.params, e_inh=e_inh)
        if old.e_inh is not None and e_inh is None:
            self.g_spike += self.g_spike_inh
            self.g_spike_inh.fill(0)
            self.g_graded_inh.fill(0)

    def set_contact_gain(self, mv_per_synapse: float) -> None:
        """Change the strength of every synapse in a living network. Learned changes are kept."""
        self.params = replace(self.params, contact_gain=float(mv_per_synapse))
        self._rebuild_weights()

    def set_slow_transmitters(self, cells) -> None:
        """Cells whose transmitter acts through slow receptors: their synapses pass no fast current."""
        self.no_fast_output = np.unique(np.asarray(cells, dtype=np.int64))
        self._rebuild_weights()

    def cut(self, edges) -> None:
        """Synapses that pass no current, by position in the edge list. Replaces any earlier cut."""
        self.cut_synapses = np.unique(np.asarray(edges, dtype=np.int64))
        self._rebuild_weights()

    def set_far_end(self, cells) -> None:
        """Cells whose spikes start far from their synapses, as in sense cells.

        Synapses onto them do not move their membrane. Inhibition turns down what each spike releases.
        """
        if self.params.e_inh is None and np.size(cells):
            raise ValueError("needs inhibition as a conductance; set e_inh first")
        if self.delay_slots > self.ref_steps:
            raise ValueError("a cell could fire again before its last spike has arrived")
        self.far_end.fill(False)
        self.far_end[np.asarray(cells, dtype=np.int64)] = True

    @property
    def _scaled_release(self) -> bool:
        return self.depression is not None or bool(self.far_end.any())

    def set_fatigue(self, depression: tuple[float, float] | None = None, adaptation: tuple[float, float] | None = None, rested=()) -> None:
        """Let synapses and cells tire. Applies to spikes, not to graded release.

        depression (f, tau ms): each spike leaves f of the cell's synaptic strength, which recovers with tau.
        adaptation (mV, tau ms): each spike holds the cell that much lower, fading with tau.
        rested: cells that neither depress nor adapt.

        Off in the fly's home (docs/background_firing_protocol.md), so it is not saved with an individual.
        """
        if depression is not None and not (0.0 < depression[0] <= 1.0 and depression[1] > 0):
            raise ValueError("depression is (fraction left in (0, 1], recovery time in ms)")
        if adaptation is not None and not (adaptation[0] >= 0 and adaptation[1] > 0):
            raise ValueError("adaptation is (mV per spike >= 0, time constant in ms)")
        if depression is not None and self.delay_slots > self.ref_steps:
            raise ValueError("a cell could fire again before its last spike has arrived")
        self.depression, self.adaptation = depression, adaptation
        self.tires.fill(True)
        self.tires[np.asarray(rested, dtype=np.int64)] = False
        self.release_left.fill(1)
        self.release_sent.fill(1)
        self.adapt.fill(0)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            v=self.v,
            g=self.g,
            g_spike=self.g_spike,
            g_graded=self.g_graded,
            g_spike_inh=self.g_spike_inh,
            g_graded_inh=self.g_graded_inh,
            drive=self.drive,
            refractory=self.refractory,
            functional_gain=self.functional_gain,
            plastic_component=self.plastic_component,
            efficacy=self.efficacy,
            counts=self.counts,
            cursor=np.int64(self.cursor),
            total_spikes=np.int64(self.total_spikes),
            sim_ms=np.float64(self.sim_ms),
            pre_trace=self.pre_trace,
            post_trace=self.post_trace,
            last_spikes=self.last_spikes,
            silent=self.silent,
            is_graded=self.is_graded,
            graded_output=self.graded_output,
            queue=np.array(self.queue, dtype=object),
            rng_state=np.array([self.rng.bit_generator.state], dtype=object),
            seed_state=np.asarray(self.rng.bit_generator.state["state"]["state"]),
            dt=np.float64(self.params.dt),
        )

    def load(self, path: Path) -> None:
        data = np.load(path, allow_pickle=True)
        self.v = data["v"]
        if "g_spike" in data.files:
            self.g_spike = data["g_spike"]
            self.g_graded = data["g_graded"]
        else:
            self.g_spike = data["g"].copy()
            self.g_graded = np.zeros_like(data["g"])
        self.g = data["g"]
        for name in ("g_spike_inh", "g_graded_inh"):
            setattr(self, name, data[name] if name in data.files else np.zeros_like(self.g_spike))
        self.drive = data["drive"]
        self.refractory = data["refractory"]
        if "functional_gain" in data.files:
            self.functional_gain = data["functional_gain"]
            self.plastic_component = data["plastic_component"]
        else:
            self.functional_gain = data["efficacy"]
            self.plastic_component = np.zeros_like(self.functional_gain)
        self.counts = data["counts"]
        self.cursor = int(data["cursor"])
        self.total_spikes = int(data["total_spikes"])
        self.sim_ms = float(data["sim_ms"])
        if "pre_trace" in data.files:
            self.pre_trace = data["pre_trace"]
        if "post_trace" in data.files:
            self.post_trace = data["post_trace"]
        if "last_spikes" in data.files:
            self.last_spikes = data["last_spikes"]
        if "silent" in data.files:
            self.silent = data["silent"].astype(bool)
        if "is_graded" in data.files:
            self.is_graded = data["is_graded"].astype(bool)
        if "graded_output" in data.files:
            self.graded_output = data["graded_output"]
        if "queue" in data.files:
            self.queue = [list(slot) for slot in data["queue"]]
        if "rng_state" in data.files:
            self.rng.bit_generator.state = data["rng_state"][0]
        self._rebuild_weights()


# Historical name. The network is mixed spiking / graded, not LIF-only.
LIFNetwork = MixedDynamicsNetwork


KNOWN_EXCITATORY_NT = frozenset({"acetylcholine"})
KNOWN_INHIBITORY_NT = frozenset({"gaba", "glutamate", "histamine"})


def dataset_validation(
    connectome: Connectome,
    *,
    models: NeuronModelTable | None = None,
    policy_name: str = "NO_SCAFFOLD",
    net: MixedDynamicsNetwork | None = None,
) -> dict:
    """Startup accounting. File size is not the verification."""
    models = models or (net.models if net is not None else assign_neuron_models(connectome))
    kind = models.kind
    n_spiking = int(np.count_nonzero(kind == NeuronKind.SPIKING_LIF.value))
    n_graded = int(np.count_nonzero(kind == NeuronKind.GRADED_RATE.value))
    n_unknown = int(connectome.n) - n_spiking - n_graded
    degrees = np.diff(connectome.pre_ptr).astype(np.int64)
    neuron_nt = np.array([str(x or "").strip().lower() for x in connectome.neurotransmitter], dtype=object)
    known = np.array(
        [(t in KNOWN_EXCITATORY_NT) or (t in KNOWN_INHIBITORY_NT) for t in neuron_nt],
        dtype=bool,
    )
    excitatory = int(np.count_nonzero(connectome.sign > 0))
    inhibitory = int(np.count_nonzero(connectome.sign < 0))
    uncertain = int((~known).astype(np.int64) @ degrees)
    dataset = str(connectome.report.get("dataset_id", "unknown"))
    malecns = "malecns" in dataset
    layers = {
        "anatomy": "MEASURED" if malecns else "SYNTHETIC",
        "transmitter": "PREDICTED/MEASURED-DERIVED" if malecns else "ASSUMED",
        "functional_gain": "ASSUMED",
        "membrane_model": "ASSUMED/LITERATURE_DERIVED",
        "motor_interface": "ENGINEERED_NEURAL_MOTOR_INTERFACE",
        "gap_junctions": "ABSENT",
        "effectome": "ABSENT",
    }
    report = {
        "dataset_id": dataset,
        "neurons": int(connectome.n),
        "directed_edges": int(connectome.n_edges),
        "anatomical_contacts": int(np.asarray(connectome.anatomical).sum(dtype=np.uint64)),
        "spiking_cells": n_spiking,
        "graded_cells": n_graded,
        "unknown_model_type": n_unknown,
        "excitatory_edges": excitatory,
        "inhibitory_edges": inhibitory,
        "uncertain_sign": uncertain,
        "no_scaffold": str(policy_name).upper() == "NO_SCAFFOLD",
        "policy_name": policy_name,
        "layers": layers,
        "functional_gain_is_not_anatomy": True,
        "gap_junctions": "ABSENT",
    }
    report["text"] = format_dataset_validation(report)
    return report


def format_dataset_validation(report: dict) -> str:
    layers = report.get("layers") or {}
    lines = [
        "MaleCNS DATASET VALIDATION",
        "",
        f"neurons:            {int(report.get('neurons', 0)):,}",
        f"directed edges:     {int(report.get('directed_edges', 0)):,}",
        f"anatomical contacts:{int(report.get('anatomical_contacts', 0)):,}",
        f"spiking cells:      {int(report.get('spiking_cells', 0)):,}",
        f"graded cells:       {int(report.get('graded_cells', 0)):,}",
        f"unknown model type: {int(report.get('unknown_model_type', 0)):,}",
        f"excitatory edges:   {int(report.get('excitatory_edges', 0)):,}",
        f"inhibitory edges:   {int(report.get('inhibitory_edges', 0)):,}",
        f"uncertain-sign:     {int(report.get('uncertain_sign', 0)):,}",
        "",
        f"NO_SCAFFOLD: {str(bool(report.get('no_scaffold'))).upper()}",
        "",
        f"anatomy:            {layers.get('anatomy', 'UNKNOWN')}",
        f"transmitter:        {layers.get('transmitter', 'UNKNOWN')}",
        f"functional_gain:    {layers.get('functional_gain', 'ASSUMED')}",
        f"membrane_model:     {layers.get('membrane_model', 'ASSUMED')}",
        f"motor_interface:    {layers.get('motor_interface', 'ENGINEERED_NEURAL_MOTOR_INTERFACE')}",
        f"gap_junctions:      {layers.get('gap_junctions', 'ABSENT')}",
    ]
    return "\n".join(lines) + "\n"
