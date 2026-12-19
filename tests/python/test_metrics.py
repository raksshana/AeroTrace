"""Evaluation-metric tests on hand-constructed inputs with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from aerotrace.evaluation import (
    CHI2_2DOF_95,
    evaluate_estimator,
    nees,
    outage_drift,
    position_errors,
    position_nees,
    position_sigma,
    rmse,
)
from aerotrace.types import EstimateHistory, GroundTruth

S = 1_000_000_000


def _truth(n: int = 11) -> GroundTruth:
    t_ns = np.arange(n, dtype=np.int64) * S
    z = np.zeros((n, 2))
    return GroundTruth(t_ns=t_ns, position=z.copy(), velocity=z.copy(), acceleration=z.copy())


def _est(truth: GroundTruth, pos_offset: np.ndarray, P_diag=(1.0, 1.0, 1.0, 1.0)) -> EstimateHistory:
    n = truth.t_ns.size
    x = np.zeros((n, 4))
    x[:, :2] = pos_offset
    P = np.tile(np.diag(P_diag), (n, 1, 1))
    return EstimateHistory(
        label="test", t_ns=truth.t_ns.copy(), x=x, P=P,
        updated=np.zeros(n, dtype=bool),
        innovation=np.full((n, 2), np.nan), S=np.full((n, 2, 2), np.nan),
    )


def test_position_error_is_euclidean() -> None:
    truth = _truth()
    est = _est(truth, np.tile([3.0, 4.0], (11, 1)))
    np.testing.assert_allclose(position_errors(truth, est), 5.0)


def test_rmse_known_values_and_masks() -> None:
    e = np.array([1.0, 1.0, 3.0, 3.0])
    assert rmse(e) == pytest.approx(np.sqrt(5.0))
    assert rmse(e, np.array([True, True, False, False])) == pytest.approx(1.0)
    assert np.isnan(rmse(e, np.zeros(4, dtype=bool)))


def test_sigma_and_nees_known_values() -> None:
    truth = _truth()
    # Offset (2, 0) with P = diag(4, 1, 1, 1): position sigma radius sqrt(5);
    # NEES = 2^2 / 4 = 1 (velocity error zero).
    est = _est(truth, np.tile([2.0, 0.0], (11, 1)), P_diag=(4.0, 1.0, 1.0, 1.0))
    np.testing.assert_allclose(position_sigma(est), np.sqrt(5.0))
    np.testing.assert_allclose(nees(truth, est), 1.0)
    np.testing.assert_allclose(position_nees(truth, est), 1.0)


def test_chi2_quantile_constant() -> None:
    # chi^2_2 CDF is 1 - exp(-x/2); the 95% point is -2 ln 0.05 = 5.9915.
    assert CHI2_2DOF_95 == pytest.approx(5.991464547, rel=1e-9)


def test_outage_drift_uses_steps_inside_window() -> None:
    t_ns = np.arange(11, dtype=np.int64) * S
    errors = np.arange(11, dtype=float)  # error = t
    sigma = 10 * np.arange(11, dtype=float)
    [d] = outage_drift(t_ns, errors, sigma, [(3.0, 7.0)])  # inside: t = 3, 4, 5, 6
    assert (d.error_at_start_m, d.error_at_end_m, d.drift_m, d.max_error_m) == (3.0, 6.0, 3.0, 6.0)
    assert d.sigma_at_end_m == 60.0


def test_evaluate_splits_nominal_and_outage() -> None:
    truth = _truth()
    offset = np.zeros((11, 2))
    offset[3:7, 0] = 2.0  # error 2 m only inside the outage window
    m = evaluate_estimator(truth, _est(truth, offset), [(3.0, 7.0)])
    assert m.rmse_nominal_m == 0.0
    assert m.rmse_outage_m == pytest.approx(2.0)
    assert m.rmse_m == pytest.approx(np.sqrt(4 * 4 / 11))
    assert m.endpoint_error_m == 0.0
    assert len(m.outages) == 1


def test_misaligned_timestamps_are_rejected() -> None:
    truth = _truth()
    other = _truth(12)
    with pytest.raises(ValueError):
        position_errors(truth, _est(other, np.zeros((12, 2))))
