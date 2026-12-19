"""Accuracy, drift and uncertainty metrics, computed against ground truth.

This is the only layer (besides the simulator) that touches
:class:`~aerotrace.types.GroundTruth`. It runs strictly **after** estimation
finishes and never feeds anything back into an estimator.

Definitions (all positions in m, in the declared world frame, with no
post-hoc alignment - the estimator and truth share the same frame and origin
by construction, so drift is never hidden by a best-fit transform):

* position error           e_k = || p_hat_k - p_true_k ||        (Euclidean, m)
* RMSE over a set K        sqrt( mean_{k in K} e_k^2 )
* endpoint error           e at the final timestamp
* outage drift             e(last step inside window) - e(window start)
* position 1-sigma radius  sigma_k = sqrt( P_xx + P_yy )         (RMS radial std, m)
* NEES (4-state)           (x_hat - x)^T P^-1 (x_hat - x)        (chi^2_4 if consistent)
                           over [p, v] only, using the marginal covariance P[:4, :4],
                           so filters with extra states are scored identically.
* 95% containment          fraction of steps whose 2-D position NEES <= 5.991
                           (the chi^2_2 95% quantile); ~0.95 if consistent.

Single-run caveat: consecutive steps are strongly correlated, so NEES and
containment from ONE run are indicative only. Use multiple seeds
(``--trials``) before drawing conclusions about consistency.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from aerotrace.simulation.outages import outage_mask
from aerotrace.types import EstimateHistory, FloatArray, GroundTruth, PositionFixStream

#: chi-squared(2) 95% quantile: -2 ln(0.05).
CHI2_2DOF_95: float = float(-2.0 * np.log(0.05))


def _check_aligned(truth: GroundTruth, est: EstimateHistory) -> None:
    if not np.array_equal(truth.t_ns, est.t_ns):
        raise ValueError("estimate and truth must share the same timestamps")


def position_errors(truth: GroundTruth, est: EstimateHistory) -> FloatArray:
    """Euclidean position error at every timestamp (m)."""
    _check_aligned(truth, est)
    return np.linalg.norm(est.position - truth.position, axis=1)


def position_sigma(est: EstimateHistory) -> FloatArray:
    """RMS radial position standard deviation sqrt(Pxx + Pyy) at every step (m)."""
    return np.sqrt(est.P[:, 0, 0] + est.P[:, 1, 1])


def nees(truth: GroundTruth, est: EstimateHistory) -> FloatArray:
    """Position-velocity (4-DOF) NEES at every step.

    Uses the marginal covariance ``P[:4, :4]``, so a filter with extra states
    (e.g. bias) is scored on exactly the same quantities as one without.
    """
    _check_aligned(truth, est)
    e = est.x[:, :4] - np.c_[truth.position, truth.velocity]
    # Solve P y = e rather than inverting P.
    y = np.linalg.solve(est.P[:, :4, :4], e[:, :, None])[:, :, 0]
    return np.einsum("ni,ni->n", e, y)


def position_nees(truth: GroundTruth, est: EstimateHistory) -> FloatArray:
    """Position-only (2-DOF) NEES at every step."""
    _check_aligned(truth, est)
    e = est.position - truth.position
    y = np.linalg.solve(est.P[:, :2, :2], e[:, :, None])[:, :, 0]
    return np.einsum("ni,ni->n", e, y)


def rmse(errors: FloatArray, mask: NDArray[np.bool_] | None = None) -> float:
    """Root-mean-square of ``errors`` over ``mask`` (NaN if the mask is empty)."""
    sel = errors if mask is None else errors[mask]
    return float(np.sqrt(np.mean(sel**2))) if sel.size else float("nan")


@dataclass(frozen=True)
class OutageDrift:
    """Error growth across one outage window.

    Attributes:
        start_s, end_s: the configured window [start, end) in seconds.
        error_at_start_m: position error at the first step inside the window.
        error_at_end_m: position error at the last step inside the window
            (just before the first post-outage fix can be applied).
        drift_m: error_at_end_m - error_at_start_m.
        max_error_m: largest position error inside the window.
        sigma_at_end_m: reported 1-sigma radius at the last step inside.
    """

    start_s: float
    end_s: float
    error_at_start_m: float
    error_at_end_m: float
    drift_m: float
    max_error_m: float
    sigma_at_end_m: float


def outage_drift(
    t_ns: NDArray[np.int64],
    errors: FloatArray,
    sigma: FloatArray,
    windows_s: Sequence[tuple[float, float]],
) -> list[OutageDrift]:
    """Per-window drift statistics. Windows with no samples inside are skipped."""
    out = []
    for start_s, end_s in windows_s:
        idx = np.flatnonzero(outage_mask(t_ns, [(start_s, end_s)]))
        if idx.size == 0:
            continue
        k0, k1 = idx[0], idx[-1]
        out.append(
            OutageDrift(
                start_s=start_s,
                end_s=end_s,
                error_at_start_m=float(errors[k0]),
                error_at_end_m=float(errors[k1]),
                drift_m=float(errors[k1] - errors[k0]),
                max_error_m=float(errors[idx].max()),
                sigma_at_end_m=float(sigma[k1]),
            )
        )
    return out


@dataclass(frozen=True)
class EstimatorMetrics:
    """Summary metrics for one estimator on one scenario run."""

    label: str
    rmse_m: float
    rmse_nominal_m: float  # steps outside any outage window
    rmse_outage_m: float   # steps inside outage windows (NaN if none)
    endpoint_error_m: float
    max_error_m: float
    mean_sigma_m: float
    final_sigma_m: float
    mean_nees: float       # 4-DOF; expected 4 if consistent (single run: indicative)
    containment_95: float  # expected ~0.95 if consistent (single run: indicative)
    outages: tuple[OutageDrift, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_estimator(
    truth: GroundTruth, est: EstimateHistory, windows_s: Sequence[tuple[float, float]]
) -> EstimatorMetrics:
    """Compute all summary metrics for one estimator run."""
    err = position_errors(truth, est)
    sig = position_sigma(est)
    in_outage = outage_mask(est.t_ns, windows_s)
    return EstimatorMetrics(
        label=est.label,
        rmse_m=rmse(err),
        rmse_nominal_m=rmse(err, ~in_outage),
        rmse_outage_m=rmse(err, in_outage),
        endpoint_error_m=float(err[-1]),
        max_error_m=float(err.max()),
        mean_sigma_m=float(sig.mean()),
        final_sigma_m=float(sig[-1]),
        mean_nees=float(nees(truth, est).mean()),
        containment_95=float(np.mean(position_nees(truth, est) <= CHI2_2DOF_95)),
        outages=tuple(outage_drift(est.t_ns, err, sig, windows_s)),
    )


def raw_fix_rmse(truth: GroundTruth, fixes: PositionFixStream) -> float:
    """RMSE of the raw position fixes themselves (context: 'GPS-only' error level)."""
    if len(fixes) == 0:
        return float("nan")
    idx = np.searchsorted(truth.t_ns, fixes.t_ns)
    if not np.array_equal(truth.t_ns[idx], fixes.t_ns):
        raise ValueError("fix timestamps must lie on the truth grid")
    return rmse(np.linalg.norm(fixes.position - truth.position[idx], axis=1))
