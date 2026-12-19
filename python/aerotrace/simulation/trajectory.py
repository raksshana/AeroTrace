"""Analytic 2D ground-truth trajectory.

Why analytic (closed-form) instead of numerically integrating a motion model?
Because then position, velocity and acceleration are *exactly* consistent
with each other at every instant, with no integration error in the answer
key. Any error we later measure belongs to the estimator, not the simulator.

Model, per axis, with ``w_k = 2*pi / period_k``::

    p(t) = p0 + v0 t + 1/2 a0 t^2 + sum_k A_k sin(w_k t + phi_k)
    v(t) =      v0   +     a0 t   + sum_k A_k w_k cos(w_k t + phi_k)
    a(t) =                 a0     - sum_k A_k w_k^2 sin(w_k t + phi_k)

Special cases used by tests:
    * stationary:          all terms zero (p0 may be non-zero)
    * constant velocity:   only p0, v0
    * constant acceleration: only p0, v0, a0
    * figure-eight:        x ~ sin(w t), y ~ sin(2 w t)
"""

from __future__ import annotations

import numpy as np

from aerotrace.config import TrajectoryConfig
from aerotrace.types import FloatArray, GroundTruth, IntArray, ns_to_s

_AXIS_INDEX = {"x": 0, "y": 1}


class AnalyticTrajectory:
    """Evaluate a :class:`TrajectoryConfig` at arbitrary times (seconds)."""

    def __init__(self, config: TrajectoryConfig) -> None:
        self._p0 = np.asarray(config.p0, dtype=np.float64)
        self._v0 = np.asarray(config.v0, dtype=np.float64)
        self._a0 = np.asarray(config.a0, dtype=np.float64)
        self._components = config.components

    def _sinusoids(self, t: FloatArray, derivative: int) -> FloatArray:
        """Sum of sinusoid terms (or their 1st/2nd time derivative), shape (N, 2)."""
        out = np.zeros((t.size, 2))
        for c in self._components:
            w = 2.0 * np.pi / c.period_s
            arg = w * t + c.phase_rad
            if derivative == 0:
                term = c.amplitude_m * np.sin(arg)
            elif derivative == 1:
                term = c.amplitude_m * w * np.cos(arg)
            else:
                term = -c.amplitude_m * w**2 * np.sin(arg)
            out[:, _AXIS_INDEX[c.axis]] += term
        return out

    def position(self, t: FloatArray) -> FloatArray:
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        tt = t[:, None]
        return self._p0 + self._v0 * tt + 0.5 * self._a0 * tt**2 + self._sinusoids(t, 0)

    def velocity(self, t: FloatArray) -> FloatArray:
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        return self._v0 + self._a0 * t[:, None] + self._sinusoids(t, 1)

    def acceleration(self, t: FloatArray) -> FloatArray:
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        return np.broadcast_to(self._a0, (t.size, 2)) + self._sinusoids(t, 2)

    def sample(self, t_ns: IntArray) -> GroundTruth:
        """Sample the trajectory on an integer-nanosecond time grid."""
        t = ns_to_s(t_ns)
        return GroundTruth(
            t_ns=np.array(t_ns, dtype=np.int64),
            position=self.position(t),
            velocity=self.velocity(t),
            acceleration=np.array(self.acceleration(t)),
        )


def make_time_grid(num_samples: int, dt_ns: int) -> IntArray:
    """Uniform integer-nanosecond grid ``0, dt, 2dt, ...`` of length ``num_samples``."""
    if num_samples < 2 or dt_ns <= 0:
        raise ValueError("need num_samples >= 2 and dt_ns > 0")
    return np.arange(num_samples, dtype=np.int64) * np.int64(dt_ns)
