"""Compiled synaptic delivery for MixedDynamicsNetwork.

These are the same loops as the NumPy versions in flybrain/network.py, in the
same order and in float32, so the membrane state is unchanged
(tests/test_kernels.py). If numba is missing, network.py keeps the NumPy path.
"""

from __future__ import annotations

try:
    from numba import njit
except Exception:  # pragma: no cover - optional dependency
    njit = None

AVAILABLE = njit is not None

if AVAILABLE:

    @njit(cache=True, boundscheck=False)
    def deliver_spikes(cells, ptr, post, weight, blocked, silent, g):
        """Add each spiking cell's weights to its targets that are neither refractory nor silenced."""
        for c in cells:
            if silent[c]:
                continue
            for e in range(ptr[c], ptr[c + 1]):
                t = post[e]
                if not blocked[t]:
                    g[t] += weight[e]

    @njit(cache=True, boundscheck=False)
    def deliver_graded(cells, amps, ptr, post, weight, silent, g):
        """Add weight x analog release for each releasing graded cell."""
        for k in range(cells.size):
            c = cells[k]
            if silent[c]:
                continue
            a = amps[k]
            for e in range(ptr[c], ptr[c + 1]):
                t = post[e]
                if not silent[t]:
                    g[t] += weight[e] * a
