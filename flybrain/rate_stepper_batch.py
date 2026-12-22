"""Batched RK4 for the half-tanh rate model that skips exactly-silent neurons.

Same scheme as flybrain.rate_stepper.RateStepper (h, held input, state not
clipped), for many replicates of one weight matrix at once. Two shortcuts,
neither of which is an approximation:

- a presynaptic neuron whose rate is exactly 0 in every replicate adds
  exactly 0 to every sum, so only the columns of neurons that have ever been
  active are multiplied (the set is checked at every RK4 stage and only grows);
- the half-tanh is exactly 0 at or below threshold, so tanh is evaluated only
  above it.

Row sums keep the CSR column order, so results are bit-identical to
RateStepper (tests/test_rate_stepper_batch.py).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


class BatchRateStepper:
    """R has shape (n_neurons, n_replicates). Parameters are (n_replicates, n_neurons), as in Network."""

    def __init__(self, W, tau, gain, threshold, fr_cap, h: float = 1e-4):
        self.W = csr_matrix(W)
        self.W.sort_indices()
        self.tau, self.threshold, self.fr_cap = (np.ascontiguousarray(np.asarray(a).T) for a in (tau, threshold, fr_cap))
        self._k = np.ascontiguousarray(np.asarray(gain).T) / self.fr_cap
        self.h = float(h)
        self.n, self.m = self.tau.shape
        self.R = np.zeros((self.n, self.m))
        self.k = 0
        self.active = np.zeros(self.n, dtype=bool)
        self._cols = np.zeros(0, dtype=np.int64)
        self._sub = None

    def _cover(self, X: np.ndarray) -> None:
        """Extend the active set to every neuron with a nonzero entry in X."""
        new = X.any(axis=1) & ~self.active
        if new.any():
            self.active |= new
            self._cols = np.flatnonzero(self.active)
            self._sub = self.W[:, self._cols]  # keeps ascending column order

    def _f(self, X: np.ndarray, I: np.ndarray) -> np.ndarray:
        self._cover(X)
        if self._sub is None:
            total = np.repeat(I[:, None], self.m, axis=1)
        else:
            total = self._sub @ X[self._cols] + I[:, None]
        d = total - self.threshold
        act = np.zeros_like(d)
        pos = d > 0
        act[pos] = self.fr_cap[pos] * np.tanh(self._k[pos] * d[pos])
        return (act - X) / self.tau

    def step(self, I: np.ndarray) -> np.ndarray:
        h, R = self.h, self.R
        k1 = self._f(R, I)
        k2 = self._f(R + h / 2 * k1, I)
        k3 = self._f(R + h / 2 * k2, I)
        k4 = self._f(R + h * k3, I)
        self.R = R + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.k += 1
        return self.R
