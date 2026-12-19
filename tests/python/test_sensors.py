"""Synthetic sensor tests: exactness without noise, and noise statistics."""

from __future__ import annotations

import numpy as np
import pytest

from aerotrace.config import SinusoidComponent, TrajectoryConfig
from aerotrace.simulation.sensors import simulate_accelerometer, simulate_position_fixes
from aerotrace.simulation.trajectory import AnalyticTrajectory, make_time_grid
from aerotrace.types import GroundTruth


@pytest.fixture
def truth() -> GroundTruth:
    cfg = TrajectoryConfig(
        components=(SinusoidComponent("x", 50.0, 60.0), SinusoidComponent("y", 25.0, 30.0))
    )
    return AnalyticTrajectory(cfg).sample(make_time_grid(12001, 10_000_000))


def test_noise_free_accelerometer_equals_truth(truth: GroundTruth) -> None:
    imu = simulate_accelerometer(truth, 0.0, (0.0, 0.0), np.random.default_rng(0))
    np.testing.assert_array_equal(imu.accel, truth.acceleration)
    np.testing.assert_array_equal(imu.t_ns, truth.t_ns)


def test_bias_is_added_exactly(truth: GroundTruth) -> None:
    imu = simulate_accelerometer(truth, 0.0, (0.02, -0.01), np.random.default_rng(0))
    np.testing.assert_allclose(imu.accel - truth.acceleration, np.tile([0.02, -0.01], (truth.t_ns.size, 1)), atol=1e-15)


def test_accelerometer_noise_statistics(truth: GroundTruth) -> None:
    """With N = 12001 samples per axis, the sample mean has std sigma/sqrt(N)
    and the sample std has relative std ~1/sqrt(2N) (~0.65%). We allow 5 of
    those standard errors, so a correct implementation fails < 1e-6 of the time
    (and the seed is fixed anyway)."""
    sigma = 0.05
    imu = simulate_accelerometer(truth, sigma, (0.0, 0.0), np.random.default_rng(42))
    err = imu.accel - truth.acceleration
    n = err.shape[0]
    assert np.all(np.abs(err.mean(axis=0)) < 5 * sigma / np.sqrt(n))
    assert np.all(np.abs(err.std(axis=0, ddof=1) / sigma - 1.0) < 5 / np.sqrt(2 * n))
    # Axes independent: correlation coefficient ~ N(0, 1/N).
    assert abs(np.corrcoef(err.T)[0, 1]) < 5 / np.sqrt(n)


def test_fixes_land_on_imu_timestamps(truth: GroundTruth) -> None:
    fixes = simulate_position_fixes(truth, 100, 0.0, np.random.default_rng(0))
    assert len(fixes) == 121  # t = 0, 1, ..., 120 s
    assert fixes.t_ns[0] == 0
    assert np.all(np.diff(fixes.t_ns) == 1_000_000_000)
    assert np.all(np.isin(fixes.t_ns, truth.t_ns))
    np.testing.assert_array_equal(fixes.position, truth.position[::100])


def test_position_fix_noise_statistics(truth: GroundTruth) -> None:
    sigma = 2.0
    fixes = simulate_position_fixes(truth, 1, sigma, np.random.default_rng(7))  # every sample
    err = fixes.position - truth.position
    n = err.shape[0]
    assert np.all(np.abs(err.mean(axis=0)) < 5 * sigma / np.sqrt(n))
    assert np.all(np.abs(err.std(axis=0, ddof=1) / sigma - 1.0) < 5 / np.sqrt(2 * n))
