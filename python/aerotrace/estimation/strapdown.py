"""3D strapdown inertial navigation (IMU-only dead reckoning).

This is the 3D counterpart of the 2D dead-reckoning baseline, and the
"nominal state" propagation the 3D error-state filter will build on. It
uses only :class:`EstimatorInputs3D` (no ground truth).

One step from ``t_k`` to ``t_{k+1}`` (``dt``), using the IMU samples at both
ends (trapezoidal rule)::

    w_mid   = (w_k + w_{k+1}) / 2
    q_{k+1} = q_k ⊗ Exp(w_mid dt)                         orientation
    a       = (R(q_k) f_k + R(q_{k+1}) f_{k+1}) / 2 + g     world acceleration
    v_{k+1} = v_k + a dt
    p_{k+1} = p_k + v_k dt + a dt^2 / 2

Why trapezoidal rather than holding sample k constant (zero-order hold, as
in the 2D filter): with *perfect* simulated IMU data at 200 Hz, holding
samples gave 0.55 m position error after 20 s (first order: halves when the
rate doubles), the trapezoidal rule ~0.1 mm. The scheme is still causal:
the step to ``t_{k+1}`` runs when sample ``k+1`` arrives.

Not modelled: coning/sculling corrections for high-frequency vibration
(irrelevant for this smooth simulated motion), Earth rotation, and gravity
variation (constant 9.81 m/s^2).
"""

from __future__ import annotations

import numpy as np

from aerotrace.geometry.fast import integrate_rate, rotmat
from aerotrace.types import FloatArray
from aerotrace.types3d import GRAVITY_W, EstimatorInputs3D, NavHistory3D


def strapdown_step(
    p: FloatArray, v: FloatArray, q: FloatArray,
    f0: FloatArray, w0: FloatArray, f1: FloatArray, w1: FloatArray, dt: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Advance (position, velocity, orientation) by dt with IMU samples at both ends.

    Args:
        p, v: (3,) position (m) and velocity (m/s) in W.
        q: (4,) orientation, body -> world.
        f0, w0: specific force (m/s^2) and angular rate (rad/s), body frame, at t_k.
        f1, w1: the same at t_{k+1}.
        dt: step (s), > 0.
    """
    if not dt > 0.0:
        raise ValueError("dt must be > 0")
    q1 = integrate_rate(q, 0.5 * (w0 + w1), dt)
    a = 0.5 * (rotmat(q) @ f0 + rotmat(q1) @ f1) + GRAVITY_W
    return p + v * dt + 0.5 * a * dt * dt, v + a * dt, q1


def run_strapdown(inputs: EstimatorInputs3D, label: str = "Strapdown (IMU only)") -> NavHistory3D:
    """Dead-reckon the whole IMU stream from the initial estimate. Ignores position fixes.

    If the initial estimate carries IMU bias estimates, they are subtracted
    from every sample (a fixed start-up calibration); otherwise the raw
    samples are integrated.
    """
    imu, ini = inputs.imu, inputs.initial
    accel, gyro = imu.accel, imu.gyro
    if ini.accel_bias is not None:
        accel = accel - ini.accel_bias
    if ini.gyro_bias is not None:
        gyro = gyro - ini.gyro_bias
    n = imu.t_ns.size
    P, V, Q = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 4))
    p, v, q = ini.position.copy(), ini.velocity.copy(), ini.orientation.copy()
    P[0], V[0], Q[0] = p, v, q
    dts = np.diff(imu.t_ns) / 1e9
    for k in range(n - 1):
        p, v, q = strapdown_step(p, v, q, accel[k], gyro[k], accel[k + 1], gyro[k + 1], dts[k])
        P[k + 1], V[k + 1], Q[k + 1] = p, v, q
    return NavHistory3D(label=label, t_ns=imu.t_ns.copy(), position=P, velocity=V, orientation=Q)
