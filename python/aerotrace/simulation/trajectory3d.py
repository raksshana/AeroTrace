"""Analytic 3D ground truth: position AND orientation in closed form.

As in 2D, everything is analytic so the answer key has no integration
error: position, velocity, acceleration, orientation, angular rate and
specific force are all exactly consistent at every instant.

**Position** (per axis x, y, z; ``w = 2 pi / period``)::

    p(t) = p0 + v0 t + 1/2 a0 t^2 + sum A sin(w t + phi)      (and derivatives)

**Orientation** from Z-Y-X Euler angle profiles, each
``angle(t) = offset + rate t + sum A sin(w t + phi)``::

    R(t) = Rz(yaw) Ry(pitch) Rx(roll)            (body -> world)

Orientation is prescribed independently of the path, like a multirotor that
can point anywhere while it moves. It is not a coordinated-flight model;
the filter does not care, it only needs consistent sensor data.

**Angular rate in the body frame** (what a perfect gyro reads), exact for
``R = Rz(psi) Ry(theta) Rx(phi)`` with Euler-angle rates::

    wx = phi' - psi' sin(theta)
    wy = theta' cos(phi) + psi' sin(phi) cos(theta)
    wz = -theta' sin(phi) + psi' cos(phi) cos(theta)

This follows from ``dR/dt = R [w_B]x`` and is checked numerically in the
tests against a finite difference of the quaternion.

**Specific force** (what a perfect accelerometer reads)::

    f_B = R^T (a_W - g_W),   g_W = [0, 0, -9.81]
"""

from __future__ import annotations

import numpy as np

from aerotrace.config3d import AngleProfile, Trajectory3DConfig
from aerotrace.geometry import quat_from_euler, rotate, quat_conjugate
from aerotrace.types import FloatArray, IntArray, ns_to_s
from aerotrace.types3d import GRAVITY_W, GroundTruth3D

_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _angle(profile: AngleProfile, t: FloatArray, derivative: int) -> FloatArray:
    """Angle profile or its first time derivative at times t (rad, rad/s)."""
    if derivative == 0:
        out = profile.offset_rad + profile.rate_rad_s * t
    else:
        out = np.full_like(t, profile.rate_rad_s)
    for c in profile.components:
        w = 2.0 * np.pi / c.period_s
        arg = w * t + c.phase_rad
        out = out + (c.amplitude_rad * np.sin(arg) if derivative == 0 else c.amplitude_rad * w * np.cos(arg))
    return out


class AnalyticTrajectory3D:
    """Evaluate a :class:`Trajectory3DConfig` at arbitrary times (seconds)."""

    def __init__(self, config: Trajectory3DConfig) -> None:
        self._cfg = config
        self._p0 = np.asarray(config.p0, dtype=np.float64)
        self._v0 = np.asarray(config.v0, dtype=np.float64)
        self._a0 = np.asarray(config.a0, dtype=np.float64)

    def _sinusoids(self, t: FloatArray, derivative: int) -> FloatArray:
        out = np.zeros((t.size, 3))
        for c in self._cfg.components:
            w = 2.0 * np.pi / c.period_s
            arg = w * t + c.phase_rad
            term = (c.amplitude_m * np.sin(arg), c.amplitude_m * w * np.cos(arg),
                    -c.amplitude_m * w**2 * np.sin(arg))[derivative]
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
        return np.broadcast_to(self._a0, (t.size, 3)) + self._sinusoids(t, 2)

    def euler(self, t: FloatArray) -> FloatArray:
        """(N, 3) ``[roll, pitch, yaw]`` in rad."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        c = self._cfg
        return np.stack([_angle(c.roll, t, 0), _angle(c.pitch, t, 0), _angle(c.yaw, t, 0)], axis=-1)

    def orientation(self, t: FloatArray) -> FloatArray:
        """(N, 4) unit quaternions, body -> world."""
        e = self.euler(t)
        return quat_from_euler(e[:, 0], e[:, 1], e[:, 2])

    def angular_rate(self, t: FloatArray) -> FloatArray:
        """(N, 3) body-frame angular velocity (rad/s), exact from Euler rates."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        c = self._cfg
        phi, theta = _angle(c.roll, t, 0), _angle(c.pitch, t, 0)
        dphi, dtheta, dpsi = _angle(c.roll, t, 1), _angle(c.pitch, t, 1), _angle(c.yaw, t, 1)
        wx = dphi - dpsi * np.sin(theta)
        wy = dtheta * np.cos(phi) + dpsi * np.sin(phi) * np.cos(theta)
        wz = -dtheta * np.sin(phi) + dpsi * np.cos(phi) * np.cos(theta)
        return np.stack([wx, wy, wz], axis=-1)

    def specific_force(self, t: FloatArray) -> FloatArray:
        """(N, 3) body-frame specific force ``R^T (a - g)`` (m/s^2)."""
        return rotate(quat_conjugate(self.orientation(t)), self.acceleration(t) - GRAVITY_W)

    def sample(self, t_ns: IntArray) -> GroundTruth3D:
        """Sample everything on an integer-nanosecond grid."""
        t = ns_to_s(t_ns)
        return GroundTruth3D(
            t_ns=np.array(t_ns, dtype=np.int64),
            position=self.position(t),
            velocity=self.velocity(t),
            acceleration=np.array(self.acceleration(t)),
            orientation=self.orientation(t),
            angular_rate=self.angular_rate(t),
            specific_force=self.specific_force(t),
        )
