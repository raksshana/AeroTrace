"""End-to-end estimator tests: replay logic, missing measurements, leakage,
dead-reckoning correctness, and statistical consistency (NEES)."""

from __future__ import annotations

import copy
import inspect
from typing import Any

import numpy as np
import pytest

from aerotrace.config import FilterConfig, config_from_dict
from aerotrace.estimation import run_dead_reckoning, run_filter, run_kalman_filter
from aerotrace.simulation import build_scenario
from aerotrace.types import (
    EstimatorInputs,
    InitialEstimate,
    PositionFixStream,
    Scenario,
)

FILTER = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0)


def _build(d: dict[str, Any]) -> Scenario:
    return build_scenario(config_from_dict(d))


def _true_state(s: Scenario) -> np.ndarray:
    return np.c_[s.truth.position, s.truth.velocity]


def _with_exact_init(s: Scenario) -> EstimatorInputs:
    """Test-only helper: oracle initialization (true initial state)."""
    x0 = _true_state(s)[0]
    return EstimatorInputs(s.inputs.imu, s.inputs.fixes, InitialEstimate(x0, s.inputs.initial.P0))


# ---------------------------------------------------------------------------
# Dead reckoning
# ---------------------------------------------------------------------------

def test_dead_reckoning_exact_for_constant_acceleration(base_config_dict: dict[str, Any]) -> None:
    d = base_config_dict
    d["trajectory"] = {"p0": [1, 2], "v0": [3, -1], "a0": [0.1, 0.05], "components": []}
    d["imu"]["noise_std"] = 0.0
    s = _build(d)
    dr = run_dead_reckoning(_with_exact_init(s), FILTER)
    np.testing.assert_allclose(dr.x, _true_state(s), atol=1e-9)


def test_dead_reckoning_noise_free_figure_eight_error_is_small(
    base_config_dict: dict[str, Any],
) -> None:
    """With no noise, the only error is the zero-order hold of a(t) over each
    10 ms step. Measured at ~6 cm worst-case over 120 s on this trajectory;
    we assert < 0.1 m, i.e. far below the metre-level noise effects."""
    d = base_config_dict
    d["timing"]["duration_s"] = 120.0
    d["imu"]["noise_std"] = 0.0
    s = _build(d)
    dr = run_dead_reckoning(_with_exact_init(s), FILTER)
    err = np.linalg.norm(dr.position - s.truth.position, axis=1)
    assert err.max() < 0.1


def test_dead_reckoning_ignores_fixes(base_config_dict: dict[str, Any]) -> None:
    a = _build(base_config_dict)
    base_config_dict["outages_s"] = [[0.0, 100.0]]  # remove every fix
    b = _build(base_config_dict)
    assert len(b.inputs.fixes) == 0
    np.testing.assert_array_equal(
        run_dead_reckoning(a.inputs, FILTER).x, run_dead_reckoning(b.inputs, FILTER).x
    )


def test_dead_reckoning_uncertainty_grows_monotonically(base_config_dict: dict[str, Any]) -> None:
    dr = run_dead_reckoning(_build(base_config_dict).inputs, FILTER)
    pos_var = dr.P[:, 0, 0] + dr.P[:, 1, 1]
    assert np.all(np.diff(pos_var) > 0)
    assert not dr.updated.any()


# ---------------------------------------------------------------------------
# Missing measurements
# ---------------------------------------------------------------------------

def test_kalman_with_no_fixes_equals_dead_reckoning(base_config_dict: dict[str, Any]) -> None:
    base_config_dict["outages_s"] = [[0.0, 1000.0]]
    s = _build(base_config_dict)
    kf, dr = run_kalman_filter(s.inputs, FILTER), run_dead_reckoning(s.inputs, FILTER)
    np.testing.assert_array_equal(kf.x, dr.x)
    np.testing.assert_array_equal(kf.P, dr.P)


def test_outage_skips_updates_and_uncertainty_grows_then_recovers(
    base_config_dict: dict[str, Any],
) -> None:
    base_config_dict["outages_s"] = [[5.0, 12.0]]
    s = _build(base_config_dict)
    kf = run_kalman_filter(s.inputs, FILTER)
    t = kf.t

    # Updates happen exactly at the available fix times, and nowhere else.
    np.testing.assert_array_equal(kf.t_ns[kf.updated], s.inputs.fixes.t_ns)
    in_outage = (t >= 5.0) & (t < 12.0)
    assert not kf.updated[in_outage].any()
    assert np.isnan(kf.innovation[in_outage]).all()

    # Position variance strictly increases throughout the outage ...
    pos_var = kf.P[:, 0, 0] + kf.P[:, 1, 1]
    k_start, k_end = np.searchsorted(t, 4.0, side="right"), np.searchsorted(t, 12.0)
    assert np.all(np.diff(pos_var[k_start:k_end]) > 0)
    # ... and drops sharply at the first fix after the outage (t = 12 s).
    assert kf.updated[k_end]
    assert pos_var[k_end] < 0.5 * pos_var[k_end - 1]


def test_fix_at_time_zero_is_applied(base_config_dict: dict[str, Any]) -> None:
    s = _build(base_config_dict)
    kf = run_kalman_filter(s.inputs, FILTER)
    assert kf.updated[0]
    assert kf.P[0, 0, 0] < s.inputs.initial.P0[0, 0]


def test_fix_off_the_imu_grid_is_rejected(base_config_dict: dict[str, Any]) -> None:
    s = _build(base_config_dict)
    bad = PositionFixStream(t_ns=np.array([5_000_000], dtype=np.int64), position=np.zeros((1, 2)))
    with pytest.raises(ValueError, match="not on the IMU grid"):
        run_filter(s.inputs.imu, bad, s.inputs.initial, FILTER, "x")


def test_irregular_timesteps_are_exact_for_constant_acceleration() -> None:
    """dt is recomputed per step, so uneven sample spacing is handled exactly."""
    from aerotrace.types import ImuStream

    rng = np.random.default_rng(3)
    t_ns = np.cumsum(np.r_[0, rng.integers(5_000_000, 20_000_000, size=499)]).astype(np.int64)
    a = np.array([0.3, -0.2])
    imu = ImuStream(t_ns=t_ns, accel=np.tile(a, (t_ns.size, 1)))
    x0 = np.array([1.0, 2.0, 0.5, 0.0])
    init = InitialEstimate(x0, np.eye(4))
    hist = run_filter(imu, None, init, FILTER, "dr")
    t = t_ns / 1e9
    np.testing.assert_allclose(hist.position, x0[:2] + x0[2:] * t[:, None] + 0.5 * a * t[:, None] ** 2, atol=1e-9)


def test_estimator_is_causal(base_config_dict: dict[str, Any]) -> None:
    """The estimate at t_k must not depend on the IMU sample taken at t_k or later.

    Corrupt one accelerometer sample at step k0: rows 0..k0 must be unchanged
    (sample k0 only drives the interval [t_k0, t_k0+1)), and row k0+1 must change.
    """
    from aerotrace.types import ImuStream

    s = _build(base_config_dict)
    k0 = 750
    accel = np.array(s.inputs.imu.accel)
    accel[k0] += [5.0, -5.0]
    corrupted = EstimatorInputs(ImuStream(s.inputs.imu.t_ns, accel), s.inputs.fixes, s.inputs.initial)
    a, b = run_kalman_filter(s.inputs, FILTER), run_kalman_filter(corrupted, FILTER)
    np.testing.assert_array_equal(a.x[: k0 + 1], b.x[: k0 + 1])
    assert not np.array_equal(a.x[k0 + 1], b.x[k0 + 1])


# ---------------------------------------------------------------------------
# Information boundary (no ground-truth leakage)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fn", [run_kalman_filter, run_dead_reckoning])
def test_estimator_signature_excludes_ground_truth(fn) -> None:
    params = inspect.signature(fn).parameters
    assert [p for p in params] == ["inputs", "params"]
    assert params["inputs"].annotation in (EstimatorInputs, "EstimatorInputs")


def test_estimate_unchanged_when_truth_is_different(base_config_dict: dict[str, Any]) -> None:
    """Swap in a completely different ground truth: estimates must not change."""
    import dataclasses

    s = _build(base_config_dict)
    other = copy.deepcopy(base_config_dict)
    other["trajectory"]["components"][0]["amplitude_m"] = 999.0
    s_fake = dataclasses.replace(s, truth=_build(other).truth)
    np.testing.assert_array_equal(
        run_kalman_filter(s.inputs, FILTER).x, run_kalman_filter(s_fake.inputs, FILTER).x
    )


# ---------------------------------------------------------------------------
# Statistical consistency
# ---------------------------------------------------------------------------

def test_matched_filter_is_statistically_consistent(base_config_dict: dict[str, Any]) -> None:
    """Average NEES over Monte Carlo runs should equal the state dimension (4).

    NEES_k = e_k^T P_k^-1 e_k with e = x_hat - x_true. If the filter is correct
    and its noise model matches the simulator, e_k ~ N(0, P_k), so NEES_k is
    chi-squared with 4 degrees of freedom (mean 4, variance 8). The mean over
    R independent runs has std sqrt(8/R); with R = 100 that is 0.28, and we
    check against a +-3.29-sigma (~99.9%) band at a few checkpoints. This is
    the strongest single test that F, B, Q, R, the update and the covariance
    bookkeeping are all mutually consistent.
    """
    d = base_config_dict
    d["timing"]["duration_s"] = 10.0
    d["outages_s"] = [[4.0, 8.0]]
    runs = 100
    nees = {"kf": [], "dr": []}
    for i in range(runs):
        d["seed"] = 5000 + i
        s = _build(d)
        xt = _true_state(s)
        for key, hist in (("kf", run_kalman_filter(s.inputs, FILTER)), ("dr", run_dead_reckoning(s.inputs, FILTER))):
            e = hist.x - xt
            nees[key].append(np.einsum("ni,nij,nj->n", e, np.linalg.inv(hist.P), e))

    half_band = 3.29 * np.sqrt(8 / runs)
    checkpoints = [0, 300, 799, 800, 1000]  # t = 0, 3 s, end of outage, first fix after, end
    for key, values in nees.items():
        mean_nees = np.mean(values, axis=0)
        for k in checkpoints:
            assert abs(mean_nees[k] - 4.0) < half_band, f"{key} NEES {mean_nees[k]:.2f} at step {k}"
