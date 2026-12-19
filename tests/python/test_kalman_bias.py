"""Tests for the bias-estimating Kalman filter ([p, v, b] state)."""

from __future__ import annotations

import copy
from math import factorial
from typing import Any

import numpy as np
import pytest

from aerotrace.config import FilterConfig, config_from_dict
from aerotrace.estimation import run_dead_reckoning, run_kalman_filter
from aerotrace.estimation.kalman_2d import process_noise
from aerotrace.estimation.kalman_bias_2d import (
    H,
    augment_initial,
    bias_process_noise,
    bias_transition_matrices,
    run_bias_kalman_filter,
)
from aerotrace.simulation import build_scenario
from aerotrace.types import EstimatorInputs, InitialEstimate, Scenario

FILTER = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0, bias_initial_std=0.05)


def _build(d: dict[str, Any]) -> Scenario:
    return build_scenario(config_from_dict(d))


def _expm(M: np.ndarray) -> np.ndarray:
    return sum(np.linalg.matrix_power(M, k) / factorial(k) for k in range(15))


# Continuous-time error dynamics: p' = v, v' = u - b, b' = w_b.
_A = np.zeros((6, 6))
_A[0:2, 2:4] = np.eye(2)
_A[2:4, 4:6] = -np.eye(2)


# ---------------------------------------------------------------------------
# Model matrices
# ---------------------------------------------------------------------------

def test_transition_is_exact_matrix_exponential() -> None:
    for dt in (0.01, 0.5, 2.0):
        F, B = bias_transition_matrices(dt)
        np.testing.assert_allclose(F, _expm(_A * dt), atol=1e-12)
        np.testing.assert_array_equal(B[4:], 0.0)  # accelerometer does not drive the bias


def test_bias_is_observable_from_position_fixes() -> None:
    F, _ = bias_transition_matrices(1.0)
    assert np.linalg.matrix_rank(np.vstack([H, H @ F, H @ F @ F])) == 6


def test_process_noise_without_random_walk_embeds_plain_model() -> None:
    """With bias_rw_std = 0, the [p, v] block equals the plain filter's Q and
    the bias rows/columns are zero."""
    Q = bias_process_noise(0.01, 0.05, 0.0)
    np.testing.assert_allclose(Q[:4, :4], process_noise(0.01, 0.05), atol=1e-20)
    np.testing.assert_array_equal(Q[4:, :], 0.0)
    np.testing.assert_array_equal(Q[:, 4:], 0.0)


def test_bias_random_walk_noise_matches_numerical_integral() -> None:
    """Q_bias = integral_0^dt e^{As} G q G^T e^{A^T s} ds, checked by quadrature."""
    dt, sigma = 0.7, 0.3
    G = np.vstack([np.zeros((4, 2)), np.eye(2)])
    s = np.linspace(0.0, dt, 4001)
    w = np.full(s.size, s[1] - s[0])
    w[[0, -1]] *= 0.5
    numeric = sigma**2 * sum(wi * (_expm(_A * si) @ G) @ (_expm(_A * si) @ G).T for si, wi in zip(s, w))
    Q = bias_process_noise(dt, 0.0, sigma)
    np.testing.assert_allclose(Q, numeric, atol=1e-9)
    np.testing.assert_array_equal(Q, Q.T)
    assert np.all(np.linalg.eigvalsh(Q) >= -1e-15)


def test_augment_initial_has_zero_bias_guess() -> None:
    init = InitialEstimate(np.array([1.0, 2.0, 3.0, 4.0]), np.diag([4.0, 4.0, 0.25, 0.25]))
    x0, P0 = augment_initial(init, 0.05)
    np.testing.assert_array_equal(x0, [1, 2, 3, 4, 0, 0])
    np.testing.assert_allclose(np.diag(P0), [4, 4, 0.25, 0.25, 0.0025, 0.0025])
    np.testing.assert_array_equal(P0[:4, 4:], 0.0)


# ---------------------------------------------------------------------------
# Behaviour on simulated data
# ---------------------------------------------------------------------------

def test_known_bias_is_cancelled_exactly(base_config_dict: dict[str, Any]) -> None:
    """Stationary, noise-free, biased accelerometer, NO fixes, and the filter
    initialized with the true bias: the bias is subtracted every step, so the
    estimate never drifts (contrast: dead reckoning drifts as 1/2 b t^2)."""
    d = base_config_dict
    d["trajectory"] = {"p0": [5.0, -3.0], "components": []}
    d["imu"] = {"noise_std": 0.0, "bias": [0.03, -0.02]}
    d["outages_s"] = [[0.0, 1000.0]]
    s = _build(d)
    x0 = np.r_[s.truth.position[0], s.truth.velocity[0]]
    inputs = EstimatorInputs(s.inputs.imu, s.inputs.fixes, InitialEstimate(x0, s.inputs.initial.P0))
    from aerotrace.estimation.kalman_bias_2d import BiasAugmentedModel
    from aerotrace.estimation.kalman_2d import measurement_noise
    from aerotrace.estimation.linear_kf import replay

    hist = replay(inputs.imu, None, np.r_[x0, 0.03, -0.02], np.eye(6),
                  BiasAugmentedModel(0.0, 0.0), measurement_noise(2.0), "known bias")
    np.testing.assert_allclose(hist.position, s.truth.position, atol=1e-9)
    drift = np.linalg.norm(run_dead_reckoning(inputs, FILTER).position[-1] - s.truth.position[-1])
    assert drift > 1.0


def test_without_fixes_matches_dead_reckoning(base_config_dict: dict[str, Any]) -> None:
    """With no fixes the bias estimate stays at its prior (0), so the position
    estimate is exactly dead reckoning; only the reported uncertainty differs
    (larger, because the bias is unknown)."""
    base_config_dict["outages_s"] = [[0.0, 1000.0]]
    base_config_dict["imu"]["bias"] = [0.02, 0.01]
    s = _build(base_config_dict)
    bk, dr = run_bias_kalman_filter(s.inputs, FILTER), run_dead_reckoning(s.inputs, FILTER)
    np.testing.assert_allclose(bk.x[:, :4], dr.x, atol=1e-9)
    np.testing.assert_array_equal(bk.x[:, 4:], 0.0)
    assert np.all(bk.P[1:, 0, 0] > dr.P[1:, 0, 0])


def test_bias_estimate_converges_with_fixes(base_config_dict: dict[str, Any]) -> None:
    d = base_config_dict
    d["timing"]["duration_s"] = 120.0
    d["imu"]["bias"] = [0.04, -0.03]
    s = _build(d)
    bk = run_bias_kalman_filter(s.inputs, FILTER)
    b_hat, b_std = bk.x[-1, 4:], np.sqrt(np.diag(bk.P[-1])[4:])
    assert np.all(b_std < 0.01)  # learned well beyond the 0.05 prior
    assert np.all(np.abs(b_hat - [0.04, -0.03]) < 4 * b_std)


def test_matches_plain_filter_structure_on_missing_fixes(base_config_dict: dict[str, Any]) -> None:
    base_config_dict["outages_s"] = [[5.0, 12.0]]
    s = _build(base_config_dict)
    bk = run_bias_kalman_filter(s.inputs, FILTER)
    np.testing.assert_array_equal(bk.t_ns[bk.updated], s.inputs.fixes.t_ns)
    pos_var = bk.P[:, 0, 0] + bk.P[:, 1, 1]
    t = bk.t
    k_start, k_end = np.searchsorted(t, 4.0, side="right"), np.searchsorted(t, 12.0)
    assert np.all(np.diff(pos_var[k_start:k_end]) > 0)
    assert pos_var[k_end] < pos_var[k_end - 1]


def test_full_state_consistency_with_random_bias(base_config_dict: dict[str, Any]) -> None:
    """Draw the true bias from the filter's own prior N(0, 0.05^2 I) each run.
    The model is then exactly matched, so the 6-state NEES must average 6.

    std of the mean over R = 100 runs: sqrt(12/100) = 0.35; band +-3.29 sigma.
    """
    d = base_config_dict
    d["timing"]["duration_s"] = 10.0
    d["outages_s"] = [[4.0, 8.0]]
    rng = np.random.default_rng(2026)
    runs = 100
    vals = []
    for i in range(runs):
        dd = copy.deepcopy(d)
        dd["seed"] = 7000 + i
        dd["imu"]["bias"] = rng.normal(0.0, 0.05, size=2).tolist()
        s = _build(dd)
        bk = run_bias_kalman_filter(s.inputs, FILTER)
        xt = np.c_[s.truth.position, s.truth.velocity, np.tile(dd["imu"]["bias"], (s.truth.t_ns.size, 1))]
        e = bk.x - xt
        vals.append(np.einsum("ni,ni->n", e, np.linalg.solve(bk.P, e[:, :, None])[:, :, 0]))
    mean_nees = np.mean(vals, axis=0)
    half = 3.29 * np.sqrt(12 / runs)
    for k in (0, 300, 799, 800, 1000):
        assert abs(mean_nees[k] - 6.0) < half, f"6-state NEES {mean_nees[k]:.2f} at step {k}"


def test_bias_filter_stays_honest_under_large_bias(base_config_dict: dict[str, Any]) -> None:
    """Where the plain filter becomes overconfident (NEES >> 4), the
    bias-estimating filter's [p, v] NEES stays near 4 during the outage."""
    from aerotrace.experiments.bias_sweep import run_bias_sweep

    d = base_config_dict
    d["timing"]["duration_s"] = 60.0
    d["outages_s"] = [[30.0, 50.0]]
    res = run_bias_sweep(config_from_dict(d), FILTER, [0.05], direction_deg=30.0, trials=30)
    est = res["levels"][0]["estimators"]
    plain, biasf = est["Kalman filter"], est["Bias-estimating KF"]
    assert plain["mean_nees_outage"]["mean"] > 50.0
    assert 2.0 < biasf["mean_nees_outage"]["mean"] < 8.0
    assert biasf["error_at_outage_end_m"]["mean"] < 0.5 * plain["error_at_outage_end_m"]["mean"]


def test_signature_excludes_ground_truth() -> None:
    import inspect

    params = inspect.signature(run_bias_kalman_filter).parameters
    assert list(params) == ["inputs", "params"]


@pytest.mark.parametrize("bad", [{"bias_initial_std": 0.0}, {"bias_rw_std": -1.0}])
def test_bias_filter_config_validation(base_config_dict: dict[str, Any], bad: dict) -> None:
    from aerotrace.config import ConfigError, filter_config_from_dict

    base_config_dict["filter"] = {"accel_noise_std": 0.05, "position_noise_std": 2.0, **bad}
    with pytest.raises(ConfigError):
        filter_config_from_dict(base_config_dict)
