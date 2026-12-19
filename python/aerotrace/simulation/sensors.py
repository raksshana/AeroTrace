"""Synthetic sensor models: accelerometer and GNSS-like position fixes.

Each function takes ground truth plus an explicit ``numpy.random.Generator``.
Passing the generator in (rather than using global ``np.random`` state) makes
every random draw traceable to a seed and keeps sensors independent: changing
how many draws one sensor makes cannot change another sensor's noise.

Measurement models (see ``aerotrace.config`` for the noise assumptions)::

    accelerometer:  a_meas[k] = a_true(t_k) + b_k + w_k,  w_k ~ N(0, sigma_a^2 I)
    bias:           b_0 = imu.bias,  b_k = b_{k-1} + n_k,  n_k ~ N(0, q dt_k I),
                    q = imu.bias_rw_std^2   (q = 0: constant bias)
    position fix:   z_j       = p_true(t_j) + v_j,       v_j ~ N(0, sigma_p^2 I)
    outlier fix:    z_j      += o_j  with probability p, o_j ~ N(0, sigma_o^2 I)
"""

from __future__ import annotations

import numpy as np

from aerotrace.types import GroundTruth, ImuStream, PositionFixStream


def simulate_bias(
    t_ns: np.ndarray,
    initial: tuple[float, float],
    rw_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Accelerometer bias at each sample: a random walk starting at ``initial``.

    Discrete-time exact for a Wiener process sampled at ``t_ns``: each step
    adds ``N(0, rw_std^2 * dt)`` per axis. The bias is then held constant over
    each IMU interval, like the measurement itself. ``rw_std = 0`` returns a
    constant bias and draws nothing from ``rng``.

    Returns:
        (N, 2) bias in m/s^2.
    """
    n = t_ns.size
    b = np.tile(np.asarray(initial, dtype=np.float64), (n, 1))
    if rw_std > 0.0 and n > 1:
        dt = np.diff(t_ns) / 1e9
        steps = rng.normal(0.0, 1.0, size=(n - 1, 2)) * (rw_std * np.sqrt(dt))[:, None]
        b[1:] += np.cumsum(steps, axis=0)
    return b


def simulate_accelerometer(
    truth: GroundTruth,
    noise_std: float,
    bias: tuple[float, float] | np.ndarray,
    rng: np.random.Generator,
) -> ImuStream:
    """Generate world-frame accelerometer samples at every truth time step.

    Args:
        truth: ground truth on the IMU grid.
        noise_std: per-sample, per-axis white-noise standard deviation (m/s^2).
        bias: additive bias, either constant [bx, by] or an (N, 2) series
            (e.g. from :func:`simulate_bias`) (m/s^2).
        rng: random generator dedicated to the accelerometer.
    """
    n = truth.t_ns.size
    noise = rng.normal(0.0, noise_std, size=(n, 2)) if noise_std > 0 else np.zeros((n, 2))
    accel = truth.acceleration + np.asarray(bias, dtype=np.float64) + noise
    return ImuStream(t_ns=truth.t_ns.copy(), accel=accel)


def simulate_position_fixes(
    truth: GroundTruth,
    decimation: int,
    noise_std: float,
    rng: np.random.Generator,
) -> PositionFixStream:
    """Generate noisy position fixes on every ``decimation``-th truth sample.

    Fixes therefore land exactly on IMU timestamps (current timing policy),
    starting at t = 0.

    Args:
        truth: ground truth on the IMU grid.
        decimation: IMU samples per fix (e.g. 100 for a 100 Hz IMU, 1 Hz fixes).
        noise_std: per-axis white-noise standard deviation (m).
        rng: random generator dedicated to the position sensor.
    """
    if decimation < 1:
        raise ValueError("decimation must be >= 1")
    idx = np.arange(0, truth.t_ns.size, decimation)
    m = idx.size
    noise = rng.normal(0.0, noise_std, size=(m, 2)) if noise_std > 0 else np.zeros((m, 2))
    return PositionFixStream(t_ns=truth.t_ns[idx].copy(), position=truth.position[idx] + noise)


def inject_outliers(
    fixes: PositionFixStream,
    prob: float,
    outlier_std: float,
    rng: np.random.Generator,
) -> tuple[PositionFixStream, np.ndarray]:
    """Turn a random subset of fixes into outliers by adding a large Gaussian error.

    Every fix draws one uniform number and one 2D Gaussian whether or not it
    becomes an outlier, so the draws do not depend on ``prob``: raising
    ``prob`` only adds outliers (the outlier set at a lower probability is a
    subset of the set at a higher one, for the same seed). ``prob = 0`` draws
    nothing and returns the fixes unchanged.

    Returns:
        (fixes_with_outliers, is_outlier) where ``is_outlier`` is an (M,) bool
        mask. The mask is ground-truth bookkeeping for evaluation only.
    """
    m = len(fixes)
    if prob <= 0.0 or m == 0:
        return fixes, np.zeros(m, dtype=bool)
    u = rng.uniform(size=m)
    offsets = rng.normal(0.0, 1.0, size=(m, 2)) * outlier_std
    is_outlier = u < prob
    position = fixes.position + offsets * is_outlier[:, None]
    return PositionFixStream(t_ns=fixes.t_ns.copy(), position=position), is_outlier
