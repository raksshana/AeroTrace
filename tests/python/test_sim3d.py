"""3D simulator tests: trajectory consistency, sensor models, scenario wiring,
and closing the loop with strapdown dead reckoning."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aerotrace.config import ConfigError
from aerotrace.config3d import config3d_from_dict, load_config3d
from aerotrace.estimation.strapdown import run_strapdown, strapdown_step
from aerotrace.geometry import quat_conjugate, quat_exp, quat_log, quat_multiply, rotate
from aerotrace.simulation.scenario3d import build_scenario3d
from aerotrace.simulation.trajectory3d import AnalyticTrajectory3D
from aerotrace.types3d import GRAVITY_W, EstimatorInputs3D, InitialEstimate3D

REPO = Path(__file__).resolve().parents[2]
G = 9.81

BASE3D: dict[str, Any] = {
    "seed": 77,
    "timing": {"duration_s": 20.0, "imu_rate_hz": 200.0, "fix_rate_hz": 1.0},
    "trajectory": {
        "p0": [0.0, 0.0, 10.0],
        "components": [
            {"axis": "x", "amplitude_m": 50.0, "period_s": 60.0},
            {"axis": "y", "amplitude_m": 25.0, "period_s": 30.0},
            {"axis": "z", "amplitude_m": 5.0, "period_s": 40.0},
        ],
    },
    "attitude": {
        "roll": {"components": [{"amplitude_rad": 0.3, "period_s": 20.0}]},
        "pitch": {"components": [{"amplitude_rad": 0.15, "period_s": 15.0, "phase_rad": 0.5}]},
        "yaw": {"rate_rad_s": 0.05, "components": [{"amplitude_rad": 0.5, "period_s": 60.0}]},
    },
    "imu": {"accel_noise_std": 0.028, "gyro_noise_std": 0.0024},
    "position_fix": {"horizontal_std": 2.0, "vertical_std": 3.0},
    "initial": {"position_std": 2.0, "velocity_std": 0.5, "attitude_std": 0.035},
}

STATIC3D: dict[str, Any] = {
    **BASE3D,
    "trajectory": {"p0": [1.0, 2.0, 3.0]},
    "attitude": {},
    "imu": {"accel_noise_std": 0.0, "gyro_noise_std": 0.0},
}


def _cfg(d: dict[str, Any], **changes: Any):
    d = copy.deepcopy(d)
    for path, value in changes.items():
        *keys, last = path.split("__")
        node = d
        for k in keys:
            node = node.setdefault(k, {})
        node[last] = value
    return config3d_from_dict(d)


def _truth_initial(s) -> EstimatorInputs3D:
    """Inputs whose initial estimate is the exact truth (for integrator checks only)."""
    tr = s.truth
    ini = InitialEstimate3D(tr.position[0].copy(), tr.velocity[0].copy(), tr.orientation[0].copy(), 1.0, 1.0, 1.0)
    return EstimatorInputs3D(s.inputs.imu, s.inputs.fixes, ini)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_default_config_loads() -> None:
    cfg = load_config3d(REPO / "configs" / "sim3d_default.yaml")
    assert cfg.timing.imu_rate_hz == 200.0
    assert cfg.position_fix.vertical_std > cfg.position_fix.horizontal_std


@pytest.mark.parametrize("change", [{"imu__gyro_nosie_std": 1.0}, {"trajectory__components": [{"axis": "w",
                                    "amplitude_m": 1, "period_s": 1}]}, {"initial__attitude_std": 0.0}])
def test_bad_config_rejected(change: dict) -> None:
    with pytest.raises(ConfigError):
        _cfg(BASE3D, **change)


# ---------------------------------------------------------------------------
# Trajectory: every quantity consistent with every other
# ---------------------------------------------------------------------------

def test_velocity_and_acceleration_are_derivatives_of_position() -> None:
    tr = AnalyticTrajectory3D(_cfg(BASE3D).trajectory)
    t, h = np.linspace(0.5, 19.5, 40), 1e-4
    np.testing.assert_allclose((tr.position(t + h) - tr.position(t - h)) / (2 * h), tr.velocity(t), atol=1e-6)
    np.testing.assert_allclose((tr.velocity(t + h) - tr.velocity(t - h)) / (2 * h), tr.acceleration(t), atol=1e-6)


def test_angular_rate_matches_the_change_in_orientation() -> None:
    """The gyro formula (from Euler rates) must equal the body-frame rate
    implied by the quaternion itself: Log(q(t-h)* ⊗ q(t+h)) / 2h."""
    tr = AnalyticTrajectory3D(_cfg(BASE3D).trajectory)
    t, h = np.linspace(0.5, 19.5, 40), 1e-4
    q0, q1 = tr.orientation(t - h), tr.orientation(t + h)
    w_numeric = quat_log(quat_multiply(quat_conjugate(q0), q1)) / (2 * h)
    np.testing.assert_allclose(tr.angular_rate(t), w_numeric, atol=1e-8)
    assert np.max(np.abs(tr.angular_rate(t))) > 0.1  # the test is not trivially passing


def test_specific_force_plus_gravity_is_the_acceleration() -> None:
    s = build_scenario3d(_cfg(BASE3D))
    tr = s.truth
    np.testing.assert_allclose(rotate(tr.orientation, tr.specific_force) + GRAVITY_W, tr.acceleration, atol=1e-12)


def test_level_and_still_reads_plus_g_up_and_zero_rate() -> None:
    s = build_scenario3d(_cfg(STATIC3D))
    np.testing.assert_allclose(s.inputs.imu.accel, np.tile([0.0, 0.0, G], (s.truth.t_ns.size, 1)), atol=1e-12)
    np.testing.assert_array_equal(s.inputs.imu.gyro, 0.0)
    np.testing.assert_allclose(s.truth.position, np.tile([1.0, 2.0, 3.0], (s.truth.t_ns.size, 1)))


# ---------------------------------------------------------------------------
# Sensor models
# ---------------------------------------------------------------------------

def test_imu_noise_and_bias_statistics() -> None:
    """Static, with constant biases: residual mean = bias, residual std = config.
    200 s at 200 Hz = 40001 samples per axis."""
    cfg = _cfg(STATIC3D, timing__duration_s=200.0, imu__accel_noise_std=0.03, imu__gyro_noise_std=0.002,
               imu__accel_bias=[0.05, -0.02, 0.01], imu__gyro_bias=[0.001, 0.0, -0.002])
    s = build_scenario3d(cfg)
    n = s.truth.t_ns.size
    ra = s.inputs.imu.accel - s.truth.specific_force
    rg = s.inputs.imu.gyro - s.truth.angular_rate
    np.testing.assert_allclose(ra.mean(axis=0), [0.05, -0.02, 0.01], atol=5 * 0.03 / np.sqrt(n))
    np.testing.assert_allclose(rg.mean(axis=0), [0.001, 0.0, -0.002], atol=5 * 0.002 / np.sqrt(n))
    np.testing.assert_allclose(ra.std(axis=0, ddof=1), 0.03, rtol=5 / np.sqrt(2 * n))
    np.testing.assert_allclose(rg.std(axis=0, ddof=1), 0.002, rtol=5 / np.sqrt(2 * n))


def test_bias_random_walk_increments() -> None:
    cfg = _cfg(STATIC3D, timing__duration_s=200.0, imu__gyro_bias_rw_std=1e-4, imu__accel_bias_rw_std=3e-3)
    s = build_scenario3d(cfg)
    dt = 1 / 200.0
    for b, q in ((s.truth.gyro_bias, 1e-4), (s.truth.accel_bias, 3e-3)):
        inc = np.diff(b, axis=0)
        np.testing.assert_allclose(inc.std(axis=0, ddof=1), q * np.sqrt(dt), rtol=5 / np.sqrt(2 * inc.shape[0]))


def test_position_fix_noise_horizontal_vs_vertical() -> None:
    s = build_scenario3d(_cfg(BASE3D, timing__duration_s=2000.0, timing__imu_rate_hz=10.0, timing__fix_rate_hz=10.0))
    rows = np.searchsorted(s.truth.t_ns, s.all_fixes.t_ns)
    err = s.all_fixes.position - s.truth.position[rows]
    m = err.shape[0]
    np.testing.assert_allclose(err.std(axis=0, ddof=1), [2.0, 2.0, 3.0], rtol=5 / np.sqrt(2 * m))


def test_initial_attitude_error_follows_the_filter_convention() -> None:
    """q_true = q_est ⊗ Exp(dtheta), dtheta ~ N(0, sigma^2 I) per axis; 300 seeds."""
    errs, pos = [], []
    for i in range(300):
        s = build_scenario3d(_cfg(BASE3D, seed=5000 + i, timing__duration_s=1.0))
        ini = s.inputs.initial
        errs.append(quat_log(quat_multiply(quat_conjugate(ini.orientation), s.truth.orientation[0])))
        pos.append(ini.position - s.truth.position[0])
    errs, pos = np.array(errs), np.array(pos)
    np.testing.assert_allclose(errs.std(axis=0, ddof=1), 0.035, rtol=5 / np.sqrt(2 * 300))
    np.testing.assert_allclose(errs.mean(axis=0), 0.0, atol=5 * 0.035 / np.sqrt(300))
    np.testing.assert_allclose(pos.std(axis=0, ddof=1), 2.0, rtol=5 / np.sqrt(2 * 300))


# ---------------------------------------------------------------------------
# Scenario wiring
# ---------------------------------------------------------------------------

def test_reproducible_and_streams_independent() -> None:
    a, b = build_scenario3d(_cfg(BASE3D)), build_scenario3d(_cfg(BASE3D))
    np.testing.assert_array_equal(a.inputs.imu.gyro, b.inputs.imu.gyro)
    c = build_scenario3d(_cfg(BASE3D, imu__gyro_noise_std=0.01))  # only gyro noise changed
    np.testing.assert_array_equal(a.inputs.imu.accel, c.inputs.imu.accel)
    np.testing.assert_array_equal(a.inputs.fixes.position, c.inputs.fixes.position)
    np.testing.assert_array_equal(a.inputs.initial.orientation, c.inputs.initial.orientation)
    assert not np.array_equal(a.inputs.imu.gyro, c.inputs.imu.gyro)
    # The other direction: switching accelerometer noise off (so it draws
    # nothing) must leave every gyro sample unchanged. A shared stream would
    # shift the gyro draws.
    d = build_scenario3d(_cfg(BASE3D, imu__accel_noise_std=0.0))
    np.testing.assert_array_equal(a.inputs.imu.gyro, d.inputs.imu.gyro)
    np.testing.assert_array_equal(a.inputs.fixes.position, d.inputs.fixes.position)


def test_outages_remove_fixes_and_inputs_hold_no_truth() -> None:
    s = build_scenario3d(_cfg(BASE3D, outages_s=[[5.0, 9.0]]))
    t = s.inputs.fixes.t_ns / 1e9
    assert not np.any((t >= 5.0) & (t < 9.0)) and 9.0 in t
    assert {f.name for f in dataclasses.fields(EstimatorInputs3D)} == {"imu", "fixes", "initial"}


# ---------------------------------------------------------------------------
# Closing the loop: integrate the simulated IMU back into the trajectory
# ---------------------------------------------------------------------------

def test_perfect_imu_dead_reckons_back_to_the_true_trajectory() -> None:
    """Noise-free IMU + true initial state: strapdown must reproduce the
    truth. Catches any sign / frame / gravity mismatch between sensor model
    and integrator, which would show up as metres of error within seconds."""
    s = build_scenario3d(_cfg(BASE3D, imu__accel_noise_std=0.0, imu__gyro_noise_std=0.0))
    h = run_strapdown(_truth_initial(s))
    pos_err = np.linalg.norm(h.position - s.truth.position, axis=1)
    att_err = np.linalg.norm(quat_log(quat_multiply(quat_conjugate(h.orientation), s.truth.orientation)), axis=1)
    assert pos_err.max() < 1e-3  # metres, after 20 s
    assert att_err.max() < 1e-6  # rad


def test_strapdown_is_second_order_accurate() -> None:
    """Doubling the IMU rate must cut the error ~4x (trapezoidal rule)."""
    errs = []
    for rate in (100.0, 200.0, 400.0):
        s = build_scenario3d(_cfg(BASE3D, timing__duration_s=10.0, timing__imu_rate_hz=rate,
                                  imu__accel_noise_std=0.0, imu__gyro_noise_std=0.0))
        h = run_strapdown(_truth_initial(s))
        errs.append(np.linalg.norm(h.position[-1] - s.truth.position[-1]))
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    np.testing.assert_allclose(ratios, 4.0, rtol=0.15)


def test_gyro_bias_causes_cubic_drift_with_the_predicted_size_and_sign() -> None:
    """Level, still IMU with a roll-rate bias b. The integrator believes it is
    rolling at angle b t, so it mis-removes gravity: a_y = -g sin(b t), giving
    y(t) = -g b t^3 / 6 (small angle). This is the 'tilt leaks gravity' effect."""
    b = 1e-3
    s = build_scenario3d(_cfg(STATIC3D, timing__duration_s=10.0, imu__gyro_bias=[b, 0.0, 0.0]))
    h = run_strapdown(_truth_initial(s))
    t = 10.0
    dy = h.position[-1, 1] - s.truth.position[-1, 1]
    assert dy == pytest.approx(-G * b * t**3 / 6, rel=1e-3)  # -1.635 m
    assert abs(h.position[-1, 0] - s.truth.position[-1, 0]) < 1e-9


def test_accel_bias_causes_quadratic_drift() -> None:
    b = 0.02
    s = build_scenario3d(_cfg(STATIC3D, timing__duration_s=10.0, imu__accel_bias=[b, 0.0, 0.0]))
    h = run_strapdown(_truth_initial(s))
    assert h.position[-1, 0] - s.truth.position[-1, 0] == pytest.approx(0.5 * b * 10.0**2, rel=1e-9)


def test_strapdown_step_constant_rotation_and_force() -> None:
    """Hand case: level, yawing at 0.1 rad/s, specific force exactly +g up
    (hovering): position and velocity must not change; yaw advances 0.1 rad/s."""
    p, v, q = np.zeros(3), np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    f, w = np.array([0.0, 0.0, G]), np.array([0.0, 0.0, 0.1])
    for _ in range(100):
        p, v, q = strapdown_step(p, v, q, f, w, f, w, 0.01)
    np.testing.assert_allclose(p, 0.0, atol=1e-12)
    np.testing.assert_allclose(v, 0.0, atol=1e-12)
    np.testing.assert_allclose(quat_log(q), [0.0, 0.0, 0.1], atol=1e-12)
    np.testing.assert_allclose(q, quat_exp(np.array([0.0, 0.0, 0.1])), atol=1e-12)


def test_run_sim3d_cli(tmp_path: Path) -> None:
    import yaml

    from aerotrace.experiments.run_sim3d import main

    cfg = copy.deepcopy(BASE3D)
    cfg["timing"]["duration_s"] = 12.0
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    assert main(["--config", str(path), "--trials", "2", "--output", str(out)]) == 0
    for name in ("drift.json", "sim3d_overview.png", "strapdown_drift.png"):
        assert (out / name).is_file(), name
