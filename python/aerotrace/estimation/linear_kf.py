"""Generic linear Kalman filter machinery shared by every 2D filter variant.

A filter variant is defined by a :class:`MotionModel` - its state dimension
and its discrete matrices ``F, B, Q`` for a step of length ``dt`` - plus the
measurement matrix ``H``. Everything else (prediction, correction, causal
replay over a sensor stream, outage handling, diagnostics) is identical for
all variants and lives here, so it is written and tested once.

Equations (see ``docs/estimation_math.md``)::

    predict:  x = F x + B u              P = F P F^T + Q
    update:   y = z - H x                S = H P H^T + R
              K = P H^T S^-1  (via linear solve)
              x = x + K y                P = (I-KH) P (I-KH)^T + K R K^T   (Joseph)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from aerotrace.types import (
    NS_PER_S,
    EstimateHistory,
    FloatArray,
    ImuStream,
    PositionFixStream,
)

MEAS_DIM = 2


class MotionModel(Protocol):
    """Discrete-time linear motion model driven by the accelerometer."""

    state_dim: int
    H: FloatArray  # (2, state_dim) measurement matrix

    def matrices(self, dt: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return ``(F, B, Q)`` for a step of ``dt`` seconds."""
        ...


def symmetrize(P: FloatArray) -> FloatArray:
    """Remove floating-point asymmetry (P is symmetric in exact arithmetic)."""
    return 0.5 * (P + P.T)


def check_state(x: FloatArray, P: FloatArray, n: int) -> None:
    if x.shape != (n,) or P.shape != (n, n):
        raise ValueError(f"expected x ({n},) and P ({n}, {n}), got {x.shape} and {P.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(P))):
        raise ValueError("state or covariance contains non-finite values")


def predict_step(
    x: FloatArray, P: FloatArray, u: FloatArray, F: FloatArray, B: FloatArray, Q: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """``x = F x + B u``,  ``P = F P F^T + Q``."""
    check_state(x, P, F.shape[0])
    if u.shape != (B.shape[1],) or not np.all(np.isfinite(u)):
        raise ValueError(f"u must be a finite ({B.shape[1]},) array")
    return F @ x + B @ u, symmetrize(F @ P @ F.T + Q)


@dataclass(frozen=True)
class UpdateResult:
    """Output of one measurement update, including diagnostics.

    Attributes:
        x: corrected state.
        P: corrected covariance.
        innovation: (2,) residual ``z - H x_pred`` (m).
        S: (2, 2) innovation covariance ``H P_pred H^T + R`` (m^2).
        K: (n, 2) Kalman gain.
    """

    x: FloatArray
    P: FloatArray
    innovation: FloatArray
    S: FloatArray
    K: FloatArray


def update_step(
    x_pred: FloatArray, P_pred: FloatArray, z: FloatArray, R: FloatArray, H: FloatArray
) -> UpdateResult:
    """Kalman correction with a linear-solve gain and the Joseph covariance form.

    Gain via a linear solve: ``K S = P_pred H^T``; transposing and using the
    symmetry of S and P_pred, ``S K^T = H P_pred``, so ``K = solve(S, H P_pred).T``.
    """
    n = H.shape[1]
    check_state(x_pred, P_pred, n)
    if z.shape != (MEAS_DIM,) or not np.all(np.isfinite(z)):
        raise ValueError("z must be a finite (2,) array")
    if R.shape != (MEAS_DIM, MEAS_DIM) or not np.allclose(R, R.T):
        raise ValueError("R must be a symmetric (2, 2) array")
    if np.any(np.linalg.eigvalsh(R) <= 0.0):
        raise ValueError("R must be positive definite")

    innovation = z - H @ x_pred
    S = symmetrize(H @ P_pred @ H.T + R)
    K = np.linalg.solve(S, H @ P_pred).T
    x = x_pred + K @ innovation
    I_KH = np.eye(n) - K @ H
    P = symmetrize(I_KH @ P_pred @ I_KH.T + K @ R @ K.T)
    return UpdateResult(x=x, P=P, innovation=innovation, S=S, K=K)


def fix_indices(imu: ImuStream, fixes: PositionFixStream) -> np.ndarray:
    """Map each fix to the IMU sample with the identical timestamp.

    Timing policy: every fix must coincide exactly with an IMU sample time
    (integer-ns equality). Anything else is rejected loudly rather than
    silently snapped to a nearby sample.
    """
    idx = np.searchsorted(imu.t_ns, fixes.t_ns)
    ok = (idx < imu.t_ns.size) & (imu.t_ns[np.minimum(idx, imu.t_ns.size - 1)] == fixes.t_ns)
    if not np.all(ok):
        bad = fixes.t_ns[~ok][:5]
        raise ValueError(f"position fix timestamps not on the IMU grid (first few, ns): {bad.tolist()}")
    return idx


def replay(
    imu: ImuStream,
    fixes: PositionFixStream | None,
    x0: FloatArray,
    P0: FloatArray,
    model: MotionModel,
    R: FloatArray,
    label: str,
) -> EstimateHistory:
    """Replay a sensor stream through predict/update and record the history.

    Processing order at each IMU timestamp ``t_k``:

    1. (k > 0) **predict** from ``t_{k-1}`` to ``t_k`` using
       ``u = imu.accel[k-1]`` and ``dt = t_k - t_{k-1}``. The sample taken at
       the *start* of an interval drives that interval (zero-order hold), so
       the filter is causal; the final IMU sample is never used.
    2. **update** if a fix exists at exactly ``t_k``; otherwise skip the update
       entirely - the covariance keeps the growth from prediction and is never
       reset artificially.

    ``dt`` is recomputed every step (irregular spacing is handled exactly) and
    the model matrices are cached per distinct ``dt``.
    """
    n_steps = imu.t_ns.size
    n = model.state_dim
    check_state(np.asarray(x0), np.asarray(P0), n)

    fix_at = np.full(n_steps, -1, dtype=np.int64)
    if fixes is not None and len(fixes) > 0:
        fix_at[fix_indices(imu, fixes)] = np.arange(len(fixes))

    xs = np.empty((n_steps, n))
    Ps = np.empty((n_steps, n, n))
    updated = np.zeros(n_steps, dtype=bool)
    innovations = np.full((n_steps, MEAS_DIM), np.nan)
    Ss = np.full((n_steps, MEAS_DIM, MEAS_DIM), np.nan)

    x = np.array(x0, dtype=np.float64)
    P = np.array(P0, dtype=np.float64)
    cache: dict[int, tuple[FloatArray, FloatArray, FloatArray]] = {}

    for k in range(n_steps):
        if k > 0:
            dt_ns = int(imu.t_ns[k] - imu.t_ns[k - 1])
            mats = cache.get(dt_ns)
            if mats is None:
                mats = cache[dt_ns] = model.matrices(dt_ns / NS_PER_S)
            x, P = predict_step(x, P, imu.accel[k - 1], *mats)

        j = fix_at[k]
        if j >= 0:
            res = update_step(x, P, fixes.position[j], R, model.H)  # type: ignore[union-attr]
            x, P = res.x, res.P
            updated[k] = True
            innovations[k] = res.innovation
            Ss[k] = res.S

        xs[k] = x
        Ps[k] = P

    return EstimateHistory(
        label=label, t_ns=imu.t_ns.copy(), x=xs, P=Ps,
        updated=updated, innovation=innovations, S=Ss,
    )
