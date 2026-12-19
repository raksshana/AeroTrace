"""Scenario-level tests: reproducibility, RNG independence, information boundary."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from aerotrace.config import config_from_dict
from aerotrace.simulation.initialization import sample_initial_estimate
from aerotrace.simulation.scenario import build_scenario
from aerotrace.types import EstimatorInputs, GroundTruth, Scenario


def _build(d: dict[str, Any]) -> Scenario:
    return build_scenario(config_from_dict(d))


def _all_arrays(s: Scenario) -> list[np.ndarray]:
    return [
        s.truth.position, s.truth.velocity, s.truth.acceleration,
        s.inputs.imu.accel, s.inputs.fixes.position, s.all_fixes.position,
        s.inputs.initial.x0, s.inputs.initial.P0,
    ]


def test_same_seed_is_bit_identical(base_config_dict: dict[str, Any]) -> None:
    a, b = _build(base_config_dict), _build(base_config_dict)
    for x, y in zip(_all_arrays(a), _all_arrays(b)):
        np.testing.assert_array_equal(x, y)


def test_different_seed_changes_noise_not_truth(base_config_dict: dict[str, Any]) -> None:
    a = _build(base_config_dict)
    base_config_dict["seed"] += 1
    b = _build(base_config_dict)
    np.testing.assert_array_equal(a.truth.position, b.truth.position)
    assert not np.array_equal(a.inputs.imu.accel, b.inputs.imu.accel)
    assert not np.array_equal(a.all_fixes.position, b.all_fixes.position)


def test_noise_streams_are_independent(base_config_dict: dict[str, Any]) -> None:
    """Changing one sensor's settings must not change another sensor's noise."""
    a = _build(base_config_dict)
    base_config_dict["imu"]["noise_std"] = 0.5
    base_config_dict["outages_s"] = [[5.0, 10.0]]
    b = _build(base_config_dict)
    np.testing.assert_array_equal(a.all_fixes.position, b.all_fixes.position)
    np.testing.assert_array_equal(a.inputs.initial.x0, b.inputs.initial.x0)
    # The IMU noise is scaled, but drawn from the same standard-normal sequence.
    np.testing.assert_allclose(
        (b.inputs.imu.accel - b.truth.acceleration) / 0.5,
        (a.inputs.imu.accel - a.truth.acceleration) / 0.05,
        atol=1e-12,
    )


def test_outage_removes_fixes_from_estimator_inputs(base_config_dict: dict[str, Any]) -> None:
    base_config_dict["outages_s"] = [[5.0, 10.0]]
    s = _build(base_config_dict)
    t_s = s.inputs.fixes.t_ns / 1e9
    assert not np.any((t_s >= 5.0) & (t_s < 10.0))
    assert len(s.all_fixes) == 21 and len(s.inputs.fixes) == 16
    assert s.fix_available.sum() == len(s.inputs.fixes)


def test_estimator_inputs_contain_no_ground_truth(base_config_dict: dict[str, Any]) -> None:
    """Structural guard: nothing reachable from EstimatorInputs is GroundTruth."""
    field_names = {f.name for f in dataclasses.fields(EstimatorInputs)}
    assert field_names == {"imu", "fixes", "initial"}
    s = _build(base_config_dict)
    for name in field_names:
        assert not isinstance(getattr(s.inputs, name), GroundTruth)


def test_scenario_arrays_are_read_only(base_config_dict: dict[str, Any]) -> None:
    s = _build(base_config_dict)
    for arr in _all_arrays(s):
        with pytest.raises(ValueError):
            arr.flat[0] = 0.0


def test_initial_estimate_error_matches_declared_covariance(
    base_config_dict: dict[str, Any],
) -> None:
    """Over many draws, x0_hat - x_true(0) should have covariance P0."""
    truth = _build(base_config_dict).truth
    rng = np.random.default_rng(99)
    n = 4000
    x_true0 = np.concatenate([truth.position[0], truth.velocity[0]])
    errs = np.array([sample_initial_estimate(truth, 2.0, 0.5, rng).x0 - x_true0 for _ in range(n)])
    expected_std = np.array([2.0, 2.0, 0.5, 0.5])
    assert np.all(np.abs(errs.mean(axis=0)) < 5 * expected_std / np.sqrt(n))
    assert np.all(np.abs(errs.std(axis=0, ddof=1) / expected_std - 1.0) < 5 / np.sqrt(2 * n))
