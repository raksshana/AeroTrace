"""Single-item fast paths of the rotation functions, for per-sample loops.

The functions in ``rotations.py`` accept batches and broadcast, which costs
NumPy call overhead that dominates when a filter calls them on one tiny
array 200 times a second. These versions do the same math on plain floats.
They follow exactly the conventions of ``rotations.py`` (Hamilton,
scalar-first, body -> world), and ``tests/python/test_rotations.py`` checks
that they agree with the reference functions on random inputs.
"""

from __future__ import annotations

import math

import numpy as np

from aerotrace.types import FloatArray

_SMALL_ANGLE = 1e-6


def qmul(p: FloatArray, q: FloatArray) -> FloatArray:
    """Hamilton product ``p ⊗ q`` of two (4,) quaternions."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    ])


def qexp(phi: FloatArray) -> FloatArray:
    """``Exp(phi)`` for one rotation vector (rad)."""
    x, y, z = phi
    theta = math.sqrt(x * x + y * y + z * z)
    if theta < _SMALL_ANGLE:
        w, k = 1.0 - theta * theta / 8.0, 0.5 - theta * theta / 48.0
    else:
        w, k = math.cos(0.5 * theta), math.sin(0.5 * theta) / theta
    return np.array([w, k * x, k * y, k * z])


def qnormalize(q: FloatArray) -> FloatArray:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    return q / n


def rotmat(q: FloatArray) -> FloatArray:
    """Rotation matrix (body -> world) of one quaternion (normalized first)."""
    w, x, y, z = qnormalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def skew3(a: FloatArray) -> FloatArray:
    x, y, z = a
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def integrate_rate(q: FloatArray, omega: FloatArray, dt: float) -> FloatArray:
    """``normalize(q ⊗ Exp(omega dt))``: body-rate orientation update."""
    return qnormalize(qmul(q, qexp(omega * dt)))
