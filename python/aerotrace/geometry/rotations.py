"""3D rotations: unit quaternions, rotation matrices, rotation vectors.

Conventions (fixed for all of AeroTrace; every function and test follows them)
------------------------------------------------------------------------------

* **Frames.** Right-handed. World frame W = ENU (x east, y north, z up).
  Body frame B = FLU (x forward, y left, z up), attached to the vehicle/IMU.
* **Quaternion layout.** Hamilton convention, scalar first:
  ``q = [w, x, y, z]`` with ``w = cos(theta/2)`` and
  ``[x, y, z] = sin(theta/2) * n`` for a rotation by ``theta`` about the
  unit axis ``n``. Multiplication ``p ⊗ q`` is the Hamilton product
  (``i^2 = j^2 = k^2 = ijk = -1``).
* **Meaning of an orientation.** ``q`` (equivalently ``R = R(q)``) rotates
  body-frame vectors into the world frame::

      v_W = R v_B = q ⊗ [0, v_B] ⊗ q*

  The columns of R are the body axes (forward, left, up) written in world
  coordinates. ``R^T`` converts world to body.
* **Composition.** ``R(p ⊗ q) = R(p) R(q)``: apply q first, then p, when
  acting on vectors.
* **Gyroscope / body rates.** An angular rate ``omega_B`` measured in the
  body frame updates the orientation by *right* multiplication::

      q(t + dt) = q(t) ⊗ Exp(omega_B dt)

* **Euler angles** (display only, never used for estimation): intrinsic
  Z-Y-X, ``R = Rz(yaw) Ry(pitch) Rx(roll)``. Signs follow the right-hand
  rule about the FLU axes, so **positive pitch is nose DOWN** (rotation
  about the left-pointing y axis) and positive yaw is a turn to the left
  (counter-clockwise seen from above). This is the ROS REP-103 convention.
* **Sign ambiguity.** ``q`` and ``-q`` are the same rotation. Functions
  that return a "unique" quaternion use ``w >= 0`` (``quat_canonical``).

All functions accept a single item (``(4,)``, ``(3,)``, ``(3, 3)``) or a
batch with leading dimensions (``(..., 4)`` etc.) and broadcast.
"""

from __future__ import annotations

import numpy as np

from aerotrace.types import FloatArray

#: Below this rotation angle (rad), series expansions replace sin(x)/x-type
#: expressions to avoid dividing by ~0. At 1e-6 rad the dropped terms are
#: ~1e-24, far below float64 resolution.
_SMALL_ANGLE = 1e-6


def _as_float(a: FloatArray | list | tuple) -> FloatArray:
    return np.asarray(a, dtype=np.float64)


def quat_identity() -> FloatArray:
    """The "no rotation" quaternion ``[1, 0, 0, 0]``."""
    return np.array([1.0, 0.0, 0.0, 0.0])


def quat_normalize(q: FloatArray) -> FloatArray:
    """Scale to unit length (removes the slow drift caused by rounding)."""
    q = _as_float(q)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(n == 0.0) or not np.all(np.isfinite(n)):
        raise ValueError("cannot normalize a zero or non-finite quaternion")
    return q / n


def quat_canonical(q: FloatArray) -> FloatArray:
    """Pick the representative with ``w >= 0`` (q and -q are the same rotation)."""
    q = _as_float(q)
    return np.where(q[..., :1] < 0.0, -q, q)


def quat_conjugate(q: FloatArray) -> FloatArray:
    """``q* = [w, -x, -y, -z]``; for a unit quaternion this is the inverse rotation."""
    q = _as_float(q)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_multiply(p: FloatArray, q: FloatArray) -> FloatArray:
    """Hamilton product ``p ⊗ q`` (rotation q first, then p).

    With ``p = [pw, pv]`` and ``q = [qw, qv]``::

        p ⊗ q = [pw qw - pv·qv,   pw qv + qw pv + pv × qv]
    """
    p, q = _as_float(p), _as_float(q)
    pw, pv = p[..., :1], p[..., 1:]
    qw, qv = q[..., :1], q[..., 1:]
    w = pw * qw - np.sum(pv * qv, axis=-1, keepdims=True)
    v = pw * qv + qw * pv + np.cross(pv, qv)
    return np.concatenate([w, v], axis=-1)


def quat_to_rotmat(q: FloatArray) -> FloatArray:
    """Rotation matrix R (body -> world) of a unit quaternion.

    ::

        R = [[1-2(y²+z²),  2(xy-wz),    2(xz+wy)  ],
             [2(xy+wz),    1-2(x²+z²),  2(yz-wx)  ],
             [2(xz-wy),    2(yz+wx),    1-2(x²+y²)]]

    The input is normalized first, so R is always a proper rotation.
    """
    w, x, y, z = np.moveaxis(quat_normalize(q), -1, 0)
    R = np.empty(np.shape(w) + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_from_rotmat(R: FloatArray) -> FloatArray:
    """Unit quaternion (``w >= 0``) of a rotation matrix (Shepperd's method).

    Directly solving for w from the trace loses precision when w is small
    (rotations near 180°). Shepperd's method instead solves for whichever
    of ``w, x, y, z`` is largest, then gets the others from off-diagonal
    terms, so it is accurate for every rotation.
    """
    R = _as_float(R)
    if R.shape[-2:] != (3, 3):
        raise ValueError("R must have shape (..., 3, 3)")
    m = R.reshape(-1, 3, 3)
    q = np.empty((m.shape[0], 4))
    tr = np.trace(m, axis1=1, axis2=2)
    diag = np.diagonal(m, axis1=1, axis2=2)
    case = np.argmax(np.column_stack([tr, diag]), axis=1)  # 0: w largest, 1..3: x, y, z
    for i in range(m.shape[0]):
        a = m[i]
        c = case[i]
        if c == 0:
            s = 2.0 * np.sqrt(1.0 + tr[i])  # s = 4w
            q[i] = [0.25 * s, (a[2, 1] - a[1, 2]) / s, (a[0, 2] - a[2, 0]) / s, (a[1, 0] - a[0, 1]) / s]
        elif c == 1:
            s = 2.0 * np.sqrt(1.0 + a[0, 0] - a[1, 1] - a[2, 2])  # s = 4x
            q[i] = [(a[2, 1] - a[1, 2]) / s, 0.25 * s, (a[0, 1] + a[1, 0]) / s, (a[0, 2] + a[2, 0]) / s]
        elif c == 2:
            s = 2.0 * np.sqrt(1.0 + a[1, 1] - a[0, 0] - a[2, 2])  # s = 4y
            q[i] = [(a[0, 2] - a[2, 0]) / s, (a[0, 1] + a[1, 0]) / s, 0.25 * s, (a[1, 2] + a[2, 1]) / s]
        else:
            s = 2.0 * np.sqrt(1.0 + a[2, 2] - a[0, 0] - a[1, 1])  # s = 4z
            q[i] = [(a[1, 0] - a[0, 1]) / s, (a[0, 2] + a[2, 0]) / s, (a[1, 2] + a[2, 1]) / s, 0.25 * s]
    return quat_canonical(quat_normalize(q)).reshape(R.shape[:-2] + (4,))


def quat_exp(rotvec: FloatArray) -> FloatArray:
    """Quaternion of a rotation vector ``phi`` (axis * angle, rad): ``Exp(phi)``.

    ``theta = |phi|``, ``q = [cos(theta/2), sin(theta/2) phi/theta]``. For
    tiny angles the Taylor series is used so ``phi = 0`` is exact.
    """
    phi = _as_float(rotvec)
    theta = np.linalg.norm(phi, axis=-1, keepdims=True)
    small = theta < _SMALL_ANGLE
    safe = np.where(small, 1.0, theta)
    w = np.where(small, 1.0 - theta**2 / 8.0, np.cos(theta / 2.0))
    k = np.where(small, 0.5 - theta**2 / 48.0, np.sin(theta / 2.0) / safe)
    return np.concatenate([w, k * phi], axis=-1)


def quat_log(q: FloatArray) -> FloatArray:
    """Rotation vector of a unit quaternion: ``Log(q)``, angle in ``[0, pi]``.

    Inverse of :func:`quat_exp` (up to the q / -q ambiguity, resolved by
    taking ``w >= 0`` so the shortest rotation is returned).
    """
    q = quat_canonical(quat_normalize(q))
    w, v = q[..., :1], q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    theta = 2.0 * np.arctan2(s, w)
    small = s < _SMALL_ANGLE
    factor = np.where(small, 2.0 / w * (1.0 - s**2 / (3.0 * w**2)), theta / np.where(small, 1.0, s))
    return factor * v


def quat_from_axis_angle(axis: FloatArray, angle: FloatArray | float) -> FloatArray:
    """Rotation by ``angle`` (rad, right-hand rule) about ``axis`` (any length > 0)."""
    axis = _as_float(axis)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    if np.any(n == 0.0):
        raise ValueError("axis must be non-zero")
    return quat_exp(axis / n * np.asarray(angle, dtype=np.float64)[..., None])


def rotate(q: FloatArray, v: FloatArray) -> FloatArray:
    """Rotate vector(s) v by q: ``R(q) v`` (body -> world under our convention)."""
    return np.einsum("...ij,...j->...i", quat_to_rotmat(q), _as_float(v))


def quat_angle_between(p: FloatArray, q: FloatArray) -> FloatArray:
    """Smallest angle (rad, in [0, pi]) of the rotation taking p to q."""
    d = quat_multiply(quat_conjugate(quat_normalize(p)), quat_normalize(q))
    return np.linalg.norm(quat_log(d), axis=-1)


def skew(v: FloatArray) -> FloatArray:
    """Cross-product matrix: ``skew(a) @ b == a × b``.

    ::

        skew([a1, a2, a3]) = [[ 0,  -a3,  a2],
                              [ a3,  0,  -a1],
                              [-a2,  a1,  0 ]]
    """
    a = _as_float(v)
    S = np.zeros(a.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -a[..., 2], a[..., 1]
    S[..., 1, 0], S[..., 1, 2] = a[..., 2], -a[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -a[..., 1], a[..., 0]
    return S


def integrate_body_rate(q: FloatArray, omega_body: FloatArray, dt: float) -> FloatArray:
    """Advance orientation by a body-frame angular rate held constant for dt.

    ``q(t + dt) = q(t) ⊗ Exp(omega_B dt)``, then renormalize. Right
    multiplication because the gyro measures rotation about the *body*
    axes. Exact when omega_B is constant over the step.
    """
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError("dt must be finite and > 0")
    return quat_normalize(quat_multiply(q, quat_exp(_as_float(omega_body) * dt)))


def quat_from_euler(roll: FloatArray | float, pitch: FloatArray | float, yaw: FloatArray | float) -> FloatArray:
    """Quaternion from Z-Y-X Euler angles (rad): ``R = Rz(yaw) Ry(pitch) Rx(roll)``.

    Display / scenario-definition helper only. Positive pitch = nose down
    (see module docstring).
    """
    r, p, y = (np.asarray(a, dtype=np.float64) for a in (roll, pitch, yaw))
    z = np.zeros(np.broadcast(r, p, y).shape)
    qx = quat_exp(np.stack([r + z, z, z], axis=-1))
    qy = quat_exp(np.stack([z, p + z, z], axis=-1))
    qz = quat_exp(np.stack([z, z, y + z], axis=-1))
    return quat_multiply(qz, quat_multiply(qy, qx))


def quat_to_euler(q: FloatArray) -> FloatArray:
    """Z-Y-X Euler angles ``[roll, pitch, yaw]`` (rad) of a quaternion.

    Pitch is in ``[-pi/2, pi/2]``. At pitch = ±90° (gimbal lock) roll and
    yaw are not separately defined (only their combination is); there roll
    is set to 0 and the whole rotation about the vertical goes into yaw.
    This is exactly why estimation never uses Euler angles.
    """
    R = quat_to_rotmat(q)
    pitch = -np.arcsin(np.clip(R[..., 2, 0], -1.0, 1.0))
    # cos(pitch) = |(R00, R10)|. Near zero, the usual atan2 formulas divide
    # ~0 by ~0; use roll = 0, for which R01 = -sin(yaw), R11 = cos(yaw).
    locked = np.hypot(R[..., 0, 0], R[..., 1, 0]) < 1e-9
    roll = np.where(locked, 0.0, np.arctan2(R[..., 2, 1], R[..., 2, 2]))
    yaw = np.where(locked, np.arctan2(-R[..., 0, 1], R[..., 1, 1]), np.arctan2(R[..., 1, 0], R[..., 0, 0]))
    return np.stack([roll, pitch, yaw], axis=-1)
