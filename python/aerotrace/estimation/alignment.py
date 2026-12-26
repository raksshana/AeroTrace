"""Static (at-rest) initial alignment of a strapdown IMU.

While the vehicle is still, the IMU sees only gravity and its own errors:

* the mean accelerometer reading ``f`` is the reaction to gravity, so
  ``u_b = f / |f|`` is world-up expressed in the body frame. This fixes roll
  and pitch (tilt);
* the mean gyroscope reading is the gyro bias (Earth rotation, 7.3e-5 rad/s,
  is below a MEMS gyro's bias and is ignored).

Heading (rotation about up) is *not* observable at rest without a
magnetometer or a gyro precise enough to sense Earth rotation, so it must
come from another source. :func:`attitude_from_up_and_north` combines the
measured up direction with an externally supplied north direction (the
TRIAD method).

Known limit: an accelerometer bias is indistinguishable from tilt at rest.
A bias ``b`` perpendicular to gravity produces a tilt error of about
``|b| / g`` (0.14 m/s^2 -> 0.8 deg), which the filter must correct later in
flight. The accelerometer bias is therefore left at zero here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerotrace.geometry import quat_from_rotmat
from aerotrace.types import FloatArray
from aerotrace.types3d import GRAVITY_MAGNITUDE

#: Stillness thresholds: the window is rejected as "not at rest" beyond these.
MAX_GYRO_STD = 0.02  # rad/s, per axis
MAX_GRAVITY_MISMATCH = 0.3  # m/s^2, | |mean f| - g |


@dataclass(frozen=True)
class StaticAlignment:
    """Result of a static alignment.

    Attributes:
        up_body: (3,) unit vector, world-up seen from the body.
        gyro_bias: (3,) mean gyro reading over the window (rad/s).
        accel_mean: (3,) mean accelerometer reading (m/s^2).
        gyro_std, accel_std: (3,) per-axis sample std over the window.
        n_samples: number of samples used.
    """

    up_body: FloatArray
    gyro_bias: FloatArray
    accel_mean: FloatArray
    gyro_std: FloatArray
    accel_std: FloatArray
    n_samples: int


class NotAtRestError(ValueError):
    """The alignment window does not look stationary."""


def static_alignment(accel: FloatArray, gyro: FloatArray, max_gyro_std: float = MAX_GYRO_STD) -> StaticAlignment:
    """Align from IMU samples recorded while the vehicle is at rest.

    Raises :class:`NotAtRestError` if the gyro varies too much or the mean
    specific force is not close to ``g`` (the window is not stationary).

    ``max_gyro_std`` can be raised for a vehicle resting with its motors
    running: the vibration is zero-mean, so it inflates the spread but not
    the mean that becomes the bias estimate. Confirm stillness some other way
    (e.g. a speed check) before raising it.
    """
    accel, gyro = np.asarray(accel, dtype=np.float64), np.asarray(gyro, dtype=np.float64)
    if accel.ndim != 2 or accel.shape[1] != 3 or accel.shape != gyro.shape or accel.shape[0] < 2:
        raise ValueError("accel and gyro must be matching (N, 3) arrays with N >= 2")
    f = accel.mean(axis=0)
    gstd = gyro.std(axis=0)
    mismatch = abs(float(np.linalg.norm(f)) - GRAVITY_MAGNITUDE)
    if np.any(gstd > max_gyro_std) or mismatch > MAX_GRAVITY_MISMATCH:
        raise NotAtRestError(f"window is not at rest: gyro std {gstd} rad/s, | |f| - g | = {mismatch:.3f} m/s^2")
    return StaticAlignment(up_body=f / np.linalg.norm(f), gyro_bias=gyro.mean(axis=0), accel_mean=f,
                           gyro_std=gstd, accel_std=accel.std(axis=0), n_samples=int(accel.shape[0]))


def attitude_from_up_and_north(up_body: FloatArray, north_body: FloatArray) -> FloatArray:
    """Body -> world quaternion from world-up and world-north seen in the body (TRIAD).

    ``up_body`` is trusted exactly; only the part of ``north_body``
    perpendicular to it is used (it sets heading only). World frame: x east,
    y north, z up.
    """
    u = np.asarray(up_body, dtype=np.float64)
    u = u / np.linalg.norm(u)
    n = np.asarray(north_body, dtype=np.float64)
    e = np.cross(n, u)
    ne = np.linalg.norm(e)
    if ne < 1e-6:
        raise ValueError("north_body must not be parallel to up_body")
    e = e / ne
    n = np.cross(u, e)
    # Rows of R (body -> world) are the world axes expressed in the body frame.
    return quat_from_rotmat(np.vstack([e, n, u]))
