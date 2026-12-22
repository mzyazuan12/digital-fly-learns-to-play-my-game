"""Compiled synaptic delivery for MixedDynamicsNetwork.

These are the same loops as the NumPy versions in flybrain/network.py, in the
same order and in float32, so the membrane state is unchanged
(tests/test_kernels.py). If numba is missing, network.py keeps the NumPy path.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - optional dependency
    njit = None

AVAILABLE = njit is not None

if AVAILABLE:

    @njit(cache=True, boundscheck=False, nogil=True)
    def deliver_spikes(cells, ptr, post, weight, blocked, silent, g):
        """Add each spiking cell's weights to its targets that are neither refractory nor silenced."""
        for c in cells:
            if silent[c]:
                continue
            for e in range(ptr[c], ptr[c + 1]):
                t = post[e]
                if not blocked[t]:
                    g[t] += weight[e]

    @njit(cache=True, boundscheck=False, nogil=True)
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

    @njit(cache=True, boundscheck=False, nogil=True)
    def deliver_spikes_split(cells, ptr, post, weight, blocked, silent, g_exc, g_inh):
        """deliver_spikes with positive weights added to g_exc and negative ones to g_inh."""
        for c in cells:
            if silent[c]:
                continue
            for e in range(ptr[c], ptr[c + 1]):
                t = post[e]
                if not blocked[t]:
                    if weight[e] < 0:
                        g_inh[t] += weight[e]
                    else:
                        g_exc[t] += weight[e]

    @njit(cache=True, boundscheck=False, nogil=True)
    def deliver_graded_split(cells, amps, ptr, post, weight, silent, g_exc, g_inh):
        """deliver_graded with positive weights added to g_exc and negative ones to g_inh."""
        for k in range(cells.size):
            c = cells[k]
            if silent[c]:
                continue
            a = amps[k]
            for e in range(ptr[c], ptr[c + 1]):
                t = post[e]
                if not silent[t]:
                    if weight[e] < 0:
                        g_inh[t] += weight[e] * a
                    else:
                        g_exc[t] += weight[e] * a

    @njit(cache=True, boundscheck=False, nogil=True)
    def deliver_spikes_scaled(cells, amps, ptr, post, weight, blocked, silent, g_exc, g_inh):
        """deliver_spikes_split with each cell's output scaled by amps. Pass one array twice to keep the signs together."""
        for k in range(cells.size):
            c = cells[k]
            if silent[c]:
                continue
            a = amps[k]
            for e in range(ptr[c], ptr[c + 1]):
                t = post[e]
                if not blocked[t]:
                    if weight[e] < 0:
                        g_inh[t] += weight[e] * a
                    else:
                        g_exc[t] += weight[e] * a

    @njit(cache=True, boundscheck=False, nogil=True)
    def _group_edges(post, ptr, order):
        nxt = ptr[:-1].copy()
        for e in range(post.size):
            t = post[e]
            order[nxt[t]] = e
            nxt[t] += 1


def edges_by_target(post: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(ptr, order): order[ptr[t]:ptr[t+1]] are the edges onto t, ascending. Same as a stable argsort of post."""
    post = np.asarray(post)
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(post.astype(np.int64, copy=False), minlength=n), out=ptr[1:])
    if AVAILABLE:
        order = np.empty(post.size, dtype=np.int32)
        _group_edges(post, ptr, order)
        return ptr, order
    return ptr, np.argsort(post, kind="stable").astype(np.int32)
