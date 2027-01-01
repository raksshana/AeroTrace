"""Data containers for the 3D simulator and estimators.

Same information boundary as the 2D containers in ``types.py``:
:class:`GroundTruth3D` is the answer key (simulator and evaluation only);
:class:`EstimatorInputs3D` is everything an estimator may see.

Frames and conventions are those of ``aerotrace.geometry.rotations``:
world W = ENU, body B = FLU, quaternions ``[w, x, y, z]`` (Hamilton) that
rotate body vectors into the world frame.

Array conventions: ``N`` IMU samples, ``M`` position fixes, float64, frozen
and read-only like the 2D containers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from aerotrace.types import FloatArray, IntArray, _check_times, _freeze, ns_to_s

#: Gravity in the world (ENU) frame, m/s^2. A constant magnitude of 9.81 is
#: used everywhere (simulator and estimators); real gravity varies with
#: latitude and altitude by ~0.5 %, which is not modelled.
GRAVITY_MAGNITUDE = 9.81
GRAVITY_W: FloatArray = np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])
GRAVITY_W.setflags(write=False)


def _check_rows(arr: np.ndarray, n: int, width: int, name: str) -> None:
    if arr.shape != (n, width):
        raise ValueError(f"{name} must have shape ({n}, {width}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")


def _check_unit_quats(q: np.ndarray, name: str) -> None:
    if not np.allclose(np.linalg.norm(q, axis=-1), 1.0, atol=1e-9):
        raise ValueError(f"{name} must contain unit quaternions")


@dataclass(frozen=True)
class GroundTruth3D:
    """True 3D motion sampled on the IMU time grid (the answer key).

    Attributes:
        t_ns: (N,) sample times, integer ns.
        position: (N, 3) position in W (m).
        velocity: (N, 3) velocity in W (m/s).
        acceleration: (N, 3) kinematic acceleration in W (m/s^2); excludes gravity.
        orientation: (N, 4) unit quaternion, body -> world.
        angular_rate: (N, 3) angular velocity in B (rad/s): what a perfect
            gyroscope reads.
        specific_force: (N, 3) ``R^T (a - g)`` in B (m/s^2): what a perfect
            accelerometer reads (9.81 up when at rest).
        accel_bias: (N, 3) true accelerometer bias (m/s^2), or None.
        gyro_bias: (N, 3) true gyroscope bias (rad/s), or None.
    """

    t_ns: IntArray
    position: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    orientation: FloatArray
    angular_rate: FloatArray
    specific_force: FloatArray
    accel_bias: FloatArray | None = None
    gyro_bias: FloatArray | None = None

    def __post_init__(self) -> None:
        _check_times(self.t_ns, "GroundTruth3D")
        n = self.t_ns.size
        for name in ("position", "velocity", "acceleration", "angular_rate", "specific_force"):
            _check_rows(getattr(self, name), n, 3, f"GroundTruth3D.{name}")
        _check_rows(self.orientation, n, 4, "GroundTruth3D.orientation")
        _check_unit_quats(self.orientation, "GroundTruth3D.orientation")
        _freeze(self.t_ns, self.position, self.velocity, self.acceleration, self.orientation,
                self.angular_rate, self.specific_force)
        for name in ("accel_bias", "gyro_bias"):
            arr = getattr(self, name)
            if arr is not None:
                _check_rows(arr, n, 3, f"GroundTruth3D.{name}")
                _freeze(arr)

    @property
    def t(self) -> FloatArray:
        return ns_to_s(self.t_ns)  # type: ignore[return-value]


@dataclass(frozen=True)
class ReferenceTrajectory3D:
    """Externally measured reference motion of a real recording (evaluation only).

    For a real dataset there is no perfect "truth": this is the dataset's
    best reference (e.g. motion capture fused offline), resampled onto the
    IMU time grid. It has the fields the evaluation metrics need, and none
    of the perfect-sensor fields of :class:`GroundTruth3D`.

    Attributes:
        t_ns: (N,) sample times, integer ns (the IMU grid).
        position, velocity: (N, 3) in W (m, m/s).
        orientation: (N, 4) unit quaternion, body -> world.
        accel_bias, gyro_bias: (N, 3) reference IMU bias estimates, or None.
            These are themselves estimates from the dataset's offline fusion.
    """

    t_ns: IntArray
    position: FloatArray
    velocity: FloatArray
    orientation: FloatArray
    accel_bias: FloatArray | None = None
    gyro_bias: FloatArray | None = None

    def __post_init__(self) -> None:
        _check_times(self.t_ns, "ReferenceTrajectory3D")
        n = self.t_ns.size
        _check_rows(self.position, n, 3, "ReferenceTrajectory3D.position")
        _check_rows(self.velocity, n, 3, "ReferenceTrajectory3D.velocity")
        _check_rows(self.orientation, n, 4, "ReferenceTrajectory3D.orientation")
        _check_unit_quats(self.orientation, "ReferenceTrajectory3D.orientation")
        _freeze(self.t_ns, self.position, self.velocity, self.orientation)
        for name in ("accel_bias", "gyro_bias"):
            arr = getattr(self, name)
            if arr is not None:
                _check_rows(arr, n, 3, f"ReferenceTrajectory3D.{name}")
                _freeze(arr)

    @property
    def t(self) -> FloatArray:
        return ns_to_s(self.t_ns)  # type: ignore[return-value]


#: Anything the 3D metrics can score against: simulated truth or a real reference.
Reference3D = GroundTruth3D | ReferenceTrajectory3D


@dataclass(frozen=True)
class ImuStream3D:
    """Strapdown IMU samples (synthetic or recorded), in the body frame.

    Sample ``k`` is taken at ``t_ns[k]``.

    Attributes:
        t_ns: (N,) sample times, integer ns.
        accel: (N, 3) measured specific force in B (m/s^2): truth + bias + noise.
            Includes the reaction to gravity: a level IMU at rest reads ~[0, 0, 9.81].
        gyro: (N, 3) measured angular rate in B (rad/s): truth + bias + noise.
    """

    t_ns: IntArray
    accel: FloatArray
    gyro: FloatArray

    def __post_init__(self) -> None:
        _check_times(self.t_ns, "ImuStream3D")
        _check_rows(self.accel, self.t_ns.size, 3, "ImuStream3D.accel")
        _check_rows(self.gyro, self.t_ns.size, 3, "ImuStream3D.gyro")
        _freeze(self.t_ns, self.accel, self.gyro)

    @property
    def t(self) -> FloatArray:
        return ns_to_s(self.t_ns)  # type: ignore[return-value]


@dataclass(frozen=True)
class PositionFixStream3D:
    """Synthetic GNSS-like 3D position fixes in W (not real satellite data).

    Attributes:
        t_ns: (M,) times, integer ns, each on the IMU grid.
        position: (M, 3) measured position (m).
    """

    t_ns: IntArray
    position: FloatArray

    def __post_init__(self) -> None:
        _check_times(self.t_ns, "PositionFixStream3D")
        _check_rows(self.position, self.t_ns.size, 3, "PositionFixStream3D.position")
        _freeze(self.t_ns, self.position)

    def __len__(self) -> int:
        return int(self.t_ns.size)


@dataclass(frozen=True)
class InitialEstimate3D:
    """Initial navigation state estimate and its declared uncertainty.

    The attitude error is defined as a small body-frame rotation vector
    ``dtheta`` with ``q_true = q_est ⊗ Exp(dtheta)``; the same definition the
    error-state filter will use.

    Attributes:
        position, velocity: (3,) estimates in W.
        orientation: (4,) unit quaternion estimate, body -> world.
        position_std, velocity_std, attitude_std: per-axis 1-sigma of the
            estimate errors (m, m/s, rad).
        accel_bias, gyro_bias: (3,) initial IMU bias estimates (m/s^2,
            rad/s), e.g. from a start-up calibration; None means zero. Their
            uncertainty is set by the filter configuration.
    """

    position: FloatArray
    velocity: FloatArray
    orientation: FloatArray
    position_std: float
    velocity_std: float
    attitude_std: float
    accel_bias: FloatArray | None = None
    gyro_bias: FloatArray | None = None

    def __post_init__(self) -> None:
        for name in ("position", "velocity"):
            a = getattr(self, name)
            if a.shape != (3,) or not np.all(np.isfinite(a)):
                raise ValueError(f"{name} must be a finite (3,) array")
        if self.orientation.shape != (4,):
            raise ValueError("orientation must be a (4,) quaternion")
        _check_unit_quats(self.orientation, "orientation")
        for name in ("position_std", "velocity_std", "attitude_std"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0")
        _freeze(self.position, self.velocity, self.orientation)
        for name in ("accel_bias", "gyro_bias"):
            a = getattr(self, name)
            if a is not None:
                if a.shape != (3,) or not np.all(np.isfinite(a)):
                    raise ValueError(f"{name} must be a finite (3,) array")
                _freeze(a)


@dataclass(frozen=True)
class EstimatorInputs3D:
    """Everything a 3D estimator may see. Contains no ground truth."""

    imu: ImuStream3D
    fixes: PositionFixStream3D
    initial: InitialEstimate3D


@dataclass(frozen=True)
class Scenario3D:
    """A generated 3D run. ``inputs`` go to estimators; the rest is evaluation-only."""

    truth: GroundTruth3D
    inputs: EstimatorInputs3D
    all_fixes: PositionFixStream3D
    fix_available: NDArray[np.bool_]
    outage_windows_s: tuple[tuple[float, float], ...]
    seed: int
    fix_is_outlier: NDArray[np.bool_] | None = None  # (M_all,), evaluation only


@dataclass(frozen=True)
class NavHistory3D:
    """Navigation-state history of a 3D estimator, one row per IMU timestamp.

    Attributes:
        label: estimator name.
        t_ns: (N,) timestamps.
        position, velocity: (N, 3) estimates in W.
        orientation: (N, 4) unit quaternions, body -> world.
    """

    label: str
    t_ns: IntArray
    position: FloatArray
    velocity: FloatArray
    orientation: FloatArray

    def __post_init__(self) -> None:
        n = self.t_ns.size
        _check_rows(self.position, n, 3, "position")
        _check_rows(self.velocity, n, 3, "velocity")
        _check_rows(self.orientation, n, 4, "orientation")
        _freeze(self.t_ns, self.position, self.velocity, self.orientation)


@dataclass(frozen=True)
class EskfHistory3D(NavHistory3D):
    """History of the 3D error-state filter: nominal state plus diagnostics.

    Attributes (in addition to :class:`NavHistory3D`):
        accel_bias, gyro_bias: (N, 3) bias estimates (m/s^2, rad/s).
        P: (N, 15, 15) error-state covariance, order
            ``[dp, dv, dtheta, db_a, db_g]`` (dtheta in the body frame).
        updated: (N,) True where a position fix was applied.
        innovation: (N, 3) ``z - p`` before the update (NaN without a fix).
        S: (N, 3, 3) innovation covariance (NaN without a fix).
        nis: (N,) ``y^T S^-1 y``; chi^2 with 3 DOF (mean 3) when honest.
            Recorded for rejected fixes too.
        rejected: (N,) True where an available fix failed the gate and was
            not applied.
        recovered: (N,) True where lockout recovery applied a fix that
            failed the gate.
        weight: (N,) weight given to each available fix: 1 = used normally,
            0 = rejected, in between = Huber down-weighted (noise ``R / w``).
            NaN where no fix was available.
    """

    accel_bias: FloatArray = None  # type: ignore[assignment]
    gyro_bias: FloatArray = None  # type: ignore[assignment]
    P: FloatArray = None  # type: ignore[assignment]
    updated: NDArray[np.bool_] = None  # type: ignore[assignment]
    innovation: FloatArray = None  # type: ignore[assignment]
    S: FloatArray = None  # type: ignore[assignment]
    nis: FloatArray = None  # type: ignore[assignment]
    rejected: NDArray[np.bool_] = None  # type: ignore[assignment]
    recovered: NDArray[np.bool_] = None  # type: ignore[assignment]
    weight: FloatArray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        super().__post_init__()
        n = self.t_ns.size
        _check_rows(self.accel_bias, n, 3, "accel_bias")
        _check_rows(self.gyro_bias, n, 3, "gyro_bias")
        if self.P.shape != (n, 15, 15) or self.updated.shape != (n,) or self.nis.shape != (n,):
            raise ValueError("P / updated / nis have inconsistent shapes")
        _freeze(self.accel_bias, self.gyro_bias, self.P, self.updated, self.innovation, self.S, self.nis)
        for name in ("rejected", "recovered", "weight"):
            arr = getattr(self, name)
            if arr is not None:
                if arr.shape != (n,):
                    raise ValueError(f"{name} must have shape ({n},)")
                _freeze(arr)


@dataclass(frozen=True)
class CameraFeatureStream:
    """Tracked image features, one entry per camera frame (what a visual filter sees).

    Features are given as undistorted normalized image coordinates
    ``(x, y) = (X/Z, Y/Z)`` in the camera frame (pixels already mapped
    through the lens model), with an id that persists while the same
    point is tracked. No depths, no poses.

    Attributes:
        t_ns: (F,) frame times, integer ns (on the IMU grid).
        ids: F arrays (n_k,) of int64 track ids.
        xy: F arrays (n_k, 2) of normalized coordinates (left / only camera).
        xy_right: optional stereo partner: F arrays (n_k, 2), the same
            features in a second camera at the same instant, in that
            camera's normalized coordinates; a row of NaN where the feature
            was not found there. None for a single camera.
    """

    t_ns: IntArray
    ids: tuple[IntArray, ...]
    xy: tuple[FloatArray, ...]
    xy_right: tuple[FloatArray, ...] | None = None

    def __post_init__(self) -> None:
        _check_times(self.t_ns, "CameraFeatureStream")
        if len(self.ids) != self.t_ns.size or len(self.xy) != self.t_ns.size:
            raise ValueError("CameraFeatureStream: one ids/xy entry per frame required")
        for i, (ids, xy) in enumerate(zip(self.ids, self.xy)):
            if ids.ndim != 1 or ids.dtype != np.int64:
                raise ValueError(f"frame {i}: ids must be a 1-D int64 array")
            if np.unique(ids).size != ids.size:
                raise ValueError(f"frame {i}: duplicate feature ids")
            _check_rows(xy, ids.size, 2, f"frame {i} xy")
            _freeze(ids, xy)
        if self.xy_right is not None:
            if len(self.xy_right) != self.t_ns.size:
                raise ValueError("CameraFeatureStream: one xy_right entry per frame required")
            for i, (ids, xr) in enumerate(zip(self.ids, self.xy_right)):
                if not isinstance(xr, np.ndarray) or xr.shape != (ids.size, 2) or xr.dtype != np.float64:
                    raise ValueError(f"frame {i}: xy_right must be float64 of shape ({ids.size}, 2)")
                nan = np.isnan(xr)
                if np.any(nan[:, 0] != nan[:, 1]) or np.any(np.isinf(xr)):
                    raise ValueError(f"frame {i}: xy_right rows must be finite or entirely NaN")
                _freeze(xr)
        _freeze(self.t_ns)

    def __len__(self) -> int:
        return int(self.t_ns.size)
