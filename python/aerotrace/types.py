"""Shared data containers for the 2D prototype.

The most important design rule in this module is the **information boundary**
between what the simulator knows and what an estimator is allowed to see:

* :class:`GroundTruth` is the answer key. Only the simulator (to generate
  measurements) and the evaluation layer (to score results) may use it.
* :class:`EstimatorInputs` bundles everything an estimator *is* allowed to
  see: IMU samples, available position fixes, and an initial estimate.
  It deliberately has no reference to ground truth.

Estimators in ``aerotrace.estimation`` accept only :class:`EstimatorInputs`,
so leaking ground truth would require an explicit, visible code change.

Array conventions: ``N`` = number of IMU samples, ``M`` = number of position
fixes. Arrays are float64 unless stated otherwise. All containers are frozen
and their arrays are made read-only, so no stage can silently mutate data
produced by an earlier stage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

NS_PER_S: int = 1_000_000_000


def ns_to_s(t_ns: IntArray | int) -> FloatArray | float:
    """Convert integer nanoseconds to float seconds."""
    return np.asarray(t_ns, dtype=np.float64) / NS_PER_S


def _freeze(*arrays: np.ndarray) -> None:
    for a in arrays:
        a.setflags(write=False)


def _check_times(t_ns: np.ndarray, name: str) -> None:
    if t_ns.ndim != 1 or t_ns.dtype != np.int64:
        raise ValueError(f"{name}.t_ns must be a 1-D int64 array")
    if t_ns.size > 1 and np.any(np.diff(t_ns) <= 0):
        raise ValueError(f"{name}.t_ns must be strictly increasing")


def _check_xy(arr: np.ndarray, n: int, name: str) -> None:
    if arr.shape != (n, 2):
        raise ValueError(f"{name} must have shape ({n}, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")


@dataclass(frozen=True)
class GroundTruth:
    """True kinematic state sampled on the IMU time grid (the answer key).

    Attributes:
        t_ns: (N,) sample times in integer nanoseconds from scenario start.
        position: (N, 2) true position [x, y] in m.
        velocity: (N, 2) true velocity [vx, vy] in m/s.
        acceleration: (N, 2) true acceleration [ax, ay] in m/s^2.
        accel_bias: (N, 2) true accelerometer bias at each sample (m/s^2),
            or None if not yet simulated. Evaluation-only, like all truth.
    """

    t_ns: IntArray
    position: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    accel_bias: FloatArray | None = None

    def __post_init__(self) -> None:
        _check_times(self.t_ns, "GroundTruth")
        n = self.t_ns.size
        _check_xy(self.position, n, "GroundTruth.position")
        _check_xy(self.velocity, n, "GroundTruth.velocity")
        _check_xy(self.acceleration, n, "GroundTruth.acceleration")
        _freeze(self.t_ns, self.position, self.velocity, self.acceleration)
        if self.accel_bias is not None:
            _check_xy(self.accel_bias, n, "GroundTruth.accel_bias")
            _freeze(self.accel_bias)

    @property
    def t(self) -> FloatArray:
        """Sample times in seconds."""
        return ns_to_s(self.t_ns)  # type: ignore[return-value]


@dataclass(frozen=True)
class ImuStream:
    """Synthetic accelerometer samples, already expressed in the world frame.

    The 2D model has no orientation and no gravity, so the "IMU" reports world-frame
    acceleration directly. Sample ``k`` is the measurement taken at
    ``t_ns[k]``; estimators treat it as constant over ``[t_k, t_{k+1})``
    (zero-order hold).

    Attributes:
        t_ns: (N,) sample times in integer nanoseconds.
        accel: (N, 2) measured acceleration in m/s^2 (truth + bias + noise).
    """

    t_ns: IntArray
    accel: FloatArray

    def __post_init__(self) -> None:
        _check_times(self.t_ns, "ImuStream")
        _check_xy(self.accel, self.t_ns.size, "ImuStream.accel")
        _freeze(self.t_ns, self.accel)

    @property
    def t(self) -> FloatArray:
        return ns_to_s(self.t_ns)  # type: ignore[return-value]


@dataclass(frozen=True)
class PositionFixStream:
    """Synthetic GNSS-like absolute position observations.

    These are *synthetic* Cartesian fixes derived from the simulated truth plus
    noise; they are not real satellite measurements.

    Attributes:
        t_ns: (M,) observation times in integer nanoseconds. Each time
            coincides exactly with an IMU sample time (current timing policy).
        position: (M, 2) measured position [x, y] in m.
    """

    t_ns: IntArray
    position: FloatArray

    def __post_init__(self) -> None:
        _check_times(self.t_ns, "PositionFixStream")
        _check_xy(self.position, self.t_ns.size, "PositionFixStream.position")
        _freeze(self.t_ns, self.position)

    @property
    def t(self) -> FloatArray:
        return ns_to_s(self.t_ns)  # type: ignore[return-value]

    def __len__(self) -> int:
        return int(self.t_ns.size)


@dataclass(frozen=True)
class InitialEstimate:
    """Initial state estimate and its declared covariance.

    State ordering is ``x = [px, py, vx, vy]`` (m, m, m/s, m/s), the same
    ordering the Kalman filter uses.

    Attributes:
        x0: (4,) initial state estimate.
        P0: (4, 4) initial covariance (symmetric positive definite), in the
            matching squared units (m^2, m^2/s, m^2/s^2).
    """

    x0: FloatArray
    P0: FloatArray

    def __post_init__(self) -> None:
        if self.x0.shape != (4,) or not np.all(np.isfinite(self.x0)):
            raise ValueError("x0 must be a finite (4,) array")
        if self.P0.shape != (4, 4) or not np.all(np.isfinite(self.P0)):
            raise ValueError("P0 must be a finite (4, 4) array")
        if not np.allclose(self.P0, self.P0.T):
            raise ValueError("P0 must be symmetric")
        if np.any(np.linalg.eigvalsh(self.P0) <= 0.0):
            raise ValueError("P0 must be positive definite")
        _freeze(self.x0, self.P0)


@dataclass(frozen=True)
class EstimatorInputs:
    """Everything an estimator is permitted to see. Contains no ground truth.

    Attributes:
        imu: accelerometer stream (every sample, including during outages).
        fixes: position fixes that survived outage removal.
        initial: initial state estimate and covariance.
    """

    imu: ImuStream
    fixes: PositionFixStream
    initial: InitialEstimate


@dataclass(frozen=True)
class Scenario:
    """A fully generated simulation run.

    The runner hands ``scenario.inputs`` to estimators and keeps
    ``scenario.truth`` (and the outage bookkeeping) for evaluation only.

    Attributes:
        truth: ground-truth kinematics (evaluation only).
        inputs: estimator-visible data.
        all_fixes: every fix generated before outages were applied
            (for plotting / diagnostics only; never given to an estimator).
        fix_available: (M_all,) bool mask, True where ``all_fixes[i]`` was
            kept (i.e. not inside an outage window).
        outage_windows_s: outage intervals ``[start, end)`` in seconds.
        seed: master random seed used to generate this scenario.
        fix_is_outlier: (M_all,) bool, True where ``all_fixes[i]`` was turned
            into an outlier. Evaluation-only; never given to an estimator.
    """

    truth: GroundTruth
    inputs: EstimatorInputs
    all_fixes: PositionFixStream
    fix_available: NDArray[np.bool_]
    outage_windows_s: tuple[tuple[float, float], ...]
    seed: int
    fix_is_outlier: NDArray[np.bool_] | None = None


@dataclass(frozen=True)
class EstimateHistory:
    """Time history of an estimator's output, one row per IMU timestamp.

    Row ``k`` is the estimate *after* all processing at ``t_ns[k]``: the
    prediction to ``t_k`` and, if a fix exists at ``t_k``, the correction.

    Attributes:
        label: human-readable estimator name, e.g. "Kalman filter".
        t_ns: (N,) timestamps in integer nanoseconds.
        x: (N, n) state estimates, n >= 4. The first four components are
            always [px, py, vx, vy] (m, m, m/s, m/s); filters with extra
            states (e.g. accelerometer bias) append them after these.
        P: (N, n, n) state covariances.
        updated: (N,) bool, True where a position fix was applied.
        innovation: (N, 2) measurement residual z - H x_pred (m); NaN where
            no fix was applied.
        S: (N, 2, 2) innovation covariance (m^2); NaN where no fix was applied.
        nis: (N,) normalized innovation squared y^T S^-1 y at every step where
            a fix was *available* (applied or rejected); NaN elsewhere. Needs
            no ground truth: ~chi^2_2 (mean 2) for an honest filter. Optional.
        rejected: (N,) bool, True where an available fix was rejected by an
            innovation gate (and therefore not applied). Optional.
        weight: (N,) weight given to the fix at each step where one was
            available: 1 = applied with its nominal noise R, 0 = rejected,
            in between = applied with inflated noise R / weight (soft
            down-weighting). NaN where no fix was available. Optional.
        recovered: (N,) bool, True where gate-lockout recovery fired (the
            covariance was reset and the fix applied despite failing the
            gate). Optional.
    """

    label: str
    t_ns: IntArray
    x: FloatArray
    P: FloatArray
    updated: NDArray[np.bool_]
    innovation: FloatArray
    S: FloatArray
    nis: FloatArray | None = None
    rejected: NDArray[np.bool_] | None = None
    weight: FloatArray | None = None
    recovered: NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        n = self.t_ns.size
        if self.x.ndim != 2 or self.x.shape[0] != n or self.x.shape[1] < 4:
            raise ValueError("x must be (N, n) with n >= 4")
        d = self.x.shape[1]
        if self.P.shape != (n, d, d):
            raise ValueError(f"P must be (N, {d}, {d}) to match x")
        if self.updated.shape != (n,) or self.innovation.shape != (n, 2) or self.S.shape != (n, 2, 2):
            raise ValueError("updated/innovation/S have inconsistent shapes")
        _freeze(self.t_ns, self.x, self.P, self.updated, self.innovation, self.S)
        for name in ("nis", "rejected", "weight", "recovered"):
            arr = getattr(self, name)
            if arr is not None:
                if arr.shape != (n,):
                    raise ValueError(f"{name} must have shape ({n},)")
                _freeze(arr)

    @property
    def t(self) -> FloatArray:
        return ns_to_s(self.t_ns)  # type: ignore[return-value]

    @property
    def position(self) -> FloatArray:
        return self.x[:, :2]

    @property
    def velocity(self) -> FloatArray:
        return self.x[:, 2:4]
