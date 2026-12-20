"""Synthetic 3D sensors: strapdown IMU (gyro + accelerometer) and position fixes.

Measurement models (noise assumptions documented in ``config3d.py``)::

    gyroscope:      w_meas[k] = w_B(t_k) + bg_k + n_g,k     n_g ~ N(0, sigma_g^2 I)
    accelerometer:  f_meas[k] = f_B(t_k) + ba_k + n_a,k     n_a ~ N(0, sigma_a^2 I)
                    f_B = R^T (a_W - g_W)   (specific force: includes the
                    reaction to gravity, so a level IMU at rest reads +9.81 on z)
    biases:         b_0 = initial,  b_k = b_{k-1} + N(0, q dt I)   (q = rw_std^2)
    position fix:   z_j = p_W(t_j) + v_j,  v_j ~ N(0, diag(sh^2, sh^2, sv^2))
    outlier fix:    z_j += o_j with probability p,  o_j ~ N(0, sigma_o^2 I)  (as in 2D)

Each source draws from its own generator, so e.g. changing the gyro noise
level cannot change the accelerometer noise draws.
"""

from __future__ import annotations

import numpy as np

from aerotrace.types3d import GroundTruth3D, ImuStream3D, PositionFixStream3D


def simulate_bias3(t_ns: np.ndarray, initial: tuple[float, float, float], rw_std: float,
                   rng: np.random.Generator) -> np.ndarray:
    """(N, 3) bias random walk starting at ``initial``; ``rw_std = 0`` -> constant, no draws."""
    n = t_ns.size
    b = np.tile(np.asarray(initial, dtype=np.float64), (n, 1))
    if rw_std > 0.0 and n > 1:
        dt = np.diff(t_ns) / 1e9
        steps = rng.normal(0.0, 1.0, size=(n - 1, 3)) * (rw_std * np.sqrt(dt))[:, None]
        b[1:] += np.cumsum(steps, axis=0)
    return b


def _white(rng: np.random.Generator, std: float, shape: tuple[int, int]) -> np.ndarray:
    return rng.normal(0.0, std, size=shape) if std > 0.0 else np.zeros(shape)


def simulate_imu(truth: GroundTruth3D, accel_noise_std: float, gyro_noise_std: float,
                 accel_bias: np.ndarray, gyro_bias: np.ndarray,
                 rng_accel: np.random.Generator, rng_gyro: np.random.Generator) -> ImuStream3D:
    """Body-frame IMU samples at every truth time step.

    Args:
        truth: ground truth on the IMU grid.
        accel_noise_std, gyro_noise_std: per-sample, per-axis white-noise std
            (m/s^2, rad/s).
        accel_bias, gyro_bias: (N, 3) bias series (or broadcastable (3,)).
        rng_accel, rng_gyro: dedicated generators.
    """
    n = truth.t_ns.size
    accel = truth.specific_force + accel_bias + _white(rng_accel, accel_noise_std, (n, 3))
    gyro = truth.angular_rate + gyro_bias + _white(rng_gyro, gyro_noise_std, (n, 3))
    return ImuStream3D(t_ns=truth.t_ns.copy(), accel=accel, gyro=gyro)


def simulate_position_fixes3(truth: GroundTruth3D, decimation: int, horizontal_std: float,
                             vertical_std: float, rng: np.random.Generator) -> PositionFixStream3D:
    """Noisy 3D position fixes on every ``decimation``-th truth sample, from t = 0."""
    if decimation < 1:
        raise ValueError("decimation must be >= 1")
    idx = np.arange(0, truth.t_ns.size, decimation)
    std = np.array([horizontal_std, horizontal_std, vertical_std])
    noise = rng.normal(0.0, 1.0, size=(idx.size, 3)) * std
    return PositionFixStream3D(t_ns=truth.t_ns[idx].copy(), position=truth.position[idx] + noise)


def inject_outliers3(fixes: PositionFixStream3D, prob: float, outlier_std: float,
                     rng: np.random.Generator) -> tuple[PositionFixStream3D, np.ndarray]:
    """Independent outliers, exactly as the 2D ``inject_outliers`` but in 3D.

    Every fix draws one uniform and one 3D Gaussian regardless of ``prob``,
    so outlier sets are nested across probabilities for the same seed.
    ``prob = 0`` draws nothing. Returns (fixes, is_outlier mask).
    """
    m = len(fixes)
    if prob <= 0.0 or m == 0:
        return fixes, np.zeros(m, dtype=bool)
    u = rng.uniform(size=m)
    offsets = rng.normal(0.0, 1.0, size=(m, 3)) * outlier_std
    is_out = u < prob
    return PositionFixStream3D(fixes.t_ns.copy(), fixes.position + offsets * is_out[:, None]), is_out
