"""Ground-truth trajectory tests: analytic special cases and self-consistency."""

from __future__ import annotations

import numpy as np
import pytest

from aerotrace.config import SinusoidComponent, TrajectoryConfig
from aerotrace.simulation.trajectory import AnalyticTrajectory, make_time_grid

T = np.linspace(0.0, 120.0, 1201)

FIGURE_EIGHT = TrajectoryConfig(
    components=(
        SinusoidComponent("x", 50.0, 60.0),
        SinusoidComponent("y", 25.0, 30.0),
    )
)


def test_stationary_platform_stays_put() -> None:
    traj = AnalyticTrajectory(TrajectoryConfig(p0=(3.0, -4.0)))
    np.testing.assert_array_equal(traj.position(T), np.tile([3.0, -4.0], (T.size, 1)))
    np.testing.assert_array_equal(traj.velocity(T), 0.0)
    np.testing.assert_array_equal(traj.acceleration(T), 0.0)


def test_constant_velocity_matches_closed_form() -> None:
    p0, v0 = np.array([1.0, 2.0]), np.array([3.0, -1.5])
    traj = AnalyticTrajectory(TrajectoryConfig(p0=tuple(p0), v0=tuple(v0)))
    np.testing.assert_allclose(traj.position(T), p0 + v0 * T[:, None], rtol=0, atol=1e-12)
    np.testing.assert_allclose(traj.velocity(T), np.tile(v0, (T.size, 1)), atol=0)
    np.testing.assert_array_equal(traj.acceleration(T), 0.0)


def test_constant_acceleration_matches_closed_form() -> None:
    p0, v0, a0 = np.array([0.0, 5.0]), np.array([1.0, 0.0]), np.array([0.2, -0.1])
    traj = AnalyticTrajectory(TrajectoryConfig(p0=tuple(p0), v0=tuple(v0), a0=tuple(a0)))
    tt = T[:, None]
    np.testing.assert_allclose(traj.position(T), p0 + v0 * tt + 0.5 * a0 * tt**2, atol=1e-10)
    np.testing.assert_allclose(traj.velocity(T), v0 + a0 * tt, atol=1e-12)
    np.testing.assert_allclose(traj.acceleration(T), np.tile(a0, (T.size, 1)), atol=0)


def test_figure_eight_known_points() -> None:
    traj = AnalyticTrajectory(FIGURE_EIGHT)
    # t = 15 s: x = 50 sin(pi/2) = 50, y = 25 sin(pi) = 0.
    np.testing.assert_allclose(traj.position(np.array([15.0])), [[50.0, 0.0]], atol=1e-12)
    # t = 0: at origin, velocity = (A_x w_x, A_y w_y) = (50*2pi/60, 25*2pi/30).
    np.testing.assert_allclose(traj.position(np.array([0.0])), [[0.0, 0.0]], atol=0)
    w = 2 * np.pi
    np.testing.assert_allclose(traj.velocity(np.array([0.0])), [[50 * w / 60, 25 * w / 30]])
    # Periodic: returns to the origin after one full x-period (60 s).
    np.testing.assert_allclose(traj.position(np.array([60.0])), [[0.0, 0.0]], atol=1e-10)


@pytest.mark.parametrize(
    "config",
    [
        FIGURE_EIGHT,
        TrajectoryConfig(
            p0=(1.0, -2.0),
            v0=(0.3, 0.7),
            a0=(0.05, -0.02),
            components=(
                SinusoidComponent("x", 10.0, 17.0, 0.4),
                SinusoidComponent("x", 2.0, 5.0, 1.1),
                SinusoidComponent("y", 7.0, 11.0, -0.8),
            ),
        ),
    ],
    ids=["figure_eight", "mixed_terms"],
)
def test_derivatives_match_finite_differences(config: TrajectoryConfig) -> None:
    """v = dp/dt and a = dv/dt, checked with a central difference.

    Central-difference truncation error is O(h^2 * f'''); with h = 1e-4 s and
    these slow trajectories that is ~1e-9, far below the 1e-6 tolerance, while
    floating-point cancellation error (~eps*|p|/h ~ 1e-10) is also negligible.
    """
    traj = AnalyticTrajectory(config)
    h = 1e-4
    fd_vel = (traj.position(T + h) - traj.position(T - h)) / (2 * h)
    fd_acc = (traj.velocity(T + h) - traj.velocity(T - h)) / (2 * h)
    np.testing.assert_allclose(fd_vel, traj.velocity(T), atol=1e-6)
    np.testing.assert_allclose(fd_acc, traj.acceleration(T), atol=1e-6)


def test_time_grid_is_exact_integer_nanoseconds() -> None:
    t_ns = make_time_grid(12001, 10_000_000)
    assert t_ns.dtype == np.int64
    assert t_ns[0] == 0
    assert t_ns[-1] == 120 * 1_000_000_000
    assert np.all(np.diff(t_ns) == 10_000_000)


def test_sample_returns_read_only_truth() -> None:
    truth = AnalyticTrajectory(FIGURE_EIGHT).sample(make_time_grid(101, 10_000_000))
    assert truth.position.shape == (101, 2)
    with pytest.raises(ValueError):
        truth.position[0, 0] = 99.0
