"""3D evaluation: errors against ground truth and consistency (NEES).

Uses ground truth, so it lives in the evaluation layer and is never called
by an estimator. The error definitions match the ESKF's error state::

    dp = p_true - p,   dv = v_true - v,   dtheta = Log(q^* ⊗ q_true)  (body frame)
    db_a = b_a,true - b_a,   db_g = b_g,true - b_g
"""

from __future__ import annotations

import numpy as np

from aerotrace.geometry import quat_conjugate, quat_log, quat_multiply, quat_to_euler, rotate
from aerotrace.types import FloatArray
from aerotrace.types3d import EskfHistory3D, GroundTruth3D, NavHistory3D


def position_errors3(truth: GroundTruth3D, est: NavHistory3D) -> FloatArray:
    """(N,) Euclidean position error (m)."""
    return np.linalg.norm(est.position - truth.position, axis=1)


def attitude_error_vectors(truth: GroundTruth3D, est: NavHistory3D) -> FloatArray:
    """(N, 3) body-frame rotation vector taking the estimate to the truth (rad)."""
    return quat_log(quat_multiply(quat_conjugate(est.orientation), truth.orientation))


def error_state(truth: GroundTruth3D, est: EskfHistory3D) -> FloatArray:
    """(N, 15) true error state in the filter's ordering and definitions."""
    zeros = np.zeros_like(truth.position)
    ba = truth.accel_bias if truth.accel_bias is not None else zeros
    bg = truth.gyro_bias if truth.gyro_bias is not None else zeros
    return np.hstack([
        truth.position - est.position,
        truth.velocity - est.velocity,
        attitude_error_vectors(truth, est),
        ba - est.accel_bias,
        bg - est.gyro_bias,
    ])


def nees3(truth: GroundTruth3D, est: EskfHistory3D, block: slice = slice(0, 15)) -> FloatArray:
    """(N,) NEES ``e^T P^-1 e`` over a block of the error state.

    Honest value = block size (15 for the full state, 9 for position,
    velocity and attitude, 3 for one 3-vector).
    """
    e = error_state(truth, est)[:, block]
    P = est.P[:, block, block]
    return np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0])


def tilt_errors(truth: GroundTruth3D, est: NavHistory3D) -> FloatArray:
    """(N,) tilt error (rad): angle between the true and estimated world-up
    direction, both seen from the body. Independent of heading.

    The body-frame components of the attitude error are *not* tilt and
    heading when the vehicle is banked: a heading error about world-vertical
    then projects onto the body x/y axes.
    """
    up = np.array([0.0, 0.0, 1.0])
    u_true = rotate(quat_conjugate(truth.orientation), up)
    u_est = rotate(quat_conjugate(est.orientation), up)
    return np.arccos(np.clip(np.sum(u_true * u_est, axis=1), -1.0, 1.0))


def heading_errors(truth: GroundTruth3D, est: NavHistory3D) -> FloatArray:
    """(N,) signed heading (yaw) error (rad), wrapped to (-pi, pi]: true yaw minus estimated yaw."""
    d = quat_to_euler(truth.orientation)[:, 2] - quat_to_euler(est.orientation)[:, 2]
    return np.angle(np.exp(1j * d))
