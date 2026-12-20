"""3D error-state Kalman filter tests."""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np
import pytest

from aerotrace.config import ConfigError
from aerotrace.config3d import FilterConfig3D, config3d_from_dict, filter3d_from_dict
from aerotrace.estimation.eskf3d import (
    N_ERR,
    TH,
    error_transition,
    eskf_update,
    inject,
    process_noise,
    run_eskf,
)
from aerotrace.estimation.strapdown import run_strapdown, strapdown_step
from aerotrace.evaluation.metrics3d import (
    attitude_error_vectors,
    error_state,
    heading_errors,
    nees3,
    position_errors3,
    tilt_errors,
)
from aerotrace.geometry import quat_conjugate, quat_exp, quat_log, quat_multiply, quat_normalize
from aerotrace.simulation.scenario3d import build_scenario3d
from aerotrace.types3d import EstimatorInputs3D, InitialEstimate3D

from test_sim3d import BASE3D, STATIC3D

FILTER = FilterConfig3D(accel_noise_std=0.028, gyro_noise_std=0.0024, horizontal_std=2.0, vertical_std=3.0)


def _cfg(d: dict[str, Any], **top: Any):
    d = copy.deepcopy(d)
    for path, value in top.items():
        *keys, last = path.split("__")
        node = d
        for k in keys:
            node = node.setdefault(k, {})
        node[last] = value
    return config3d_from_dict(d)


def _error_between(xt, x) -> np.ndarray:
    return np.concatenate([xt[0] - x[0], xt[1] - x[1], quat_log(quat_multiply(quat_conjugate(x[2]), xt[2])),
                           xt[3] - x[3], xt[4] - x[4]])


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def test_error_transition_matches_numerical_jacobian() -> None:
    """F must equal d(error after step)/d(error before step) of the actual
    nonlinear step. Every sign / frame / ordering mistake in F fails this."""
    rng = np.random.default_rng(0)
    x = (rng.normal(size=3), rng.normal(size=3), quat_normalize(rng.normal(size=4)),
         0.05 * rng.normal(size=3), 0.01 * rng.normal(size=3))
    f0, f1 = np.array([0.5, -0.3, 9.9]), np.array([0.6, -0.2, 9.7])
    w0, w1 = np.array([0.2, -0.4, 0.3]), np.array([0.25, -0.35, 0.28])
    dt = 0.005

    def prop(s):
        p, v, q, ba, bg = s
        return (*strapdown_step(p, v, q, f0 - ba, w0 - bg, f1 - ba, w1 - bg, dt), ba, bg)

    x1 = prop(x)
    F = error_transition(x[2], x1[2], f0 - x[3], f1 - x[3], 0.5 * (w0 + w1) - x[4], dt)
    eps, J = 1e-6, np.zeros((N_ERR, N_ERR))
    for i in range(N_ERR):
        d = np.zeros(N_ERR)
        d[i] = eps
        plus = _error_between(prop(inject(x, d)), x1)
        d[i] = -eps
        minus = _error_between(prop(inject(x, d)), x1)
        J[:, i] = (plus - minus) / (2 * eps)
    np.testing.assert_allclose(F, J, atol=1e-7)


def test_inject_follows_the_error_definition() -> None:
    q = quat_normalize(np.array([0.3, -0.2, 0.9, 0.1]))
    x = (np.zeros(3), np.zeros(3), q, np.zeros(3), np.zeros(3))
    dx = np.zeros(N_ERR)
    dx[TH] = [0.01, -0.02, 0.03]
    np.testing.assert_allclose(inject(x, dx)[2], quat_multiply(q, quat_exp(dx[TH])), atol=1e-15)


def test_process_noise_is_symmetric_psd_and_has_the_right_scale() -> None:
    cfg = dataclasses.replace(FILTER, accel_bias_rw_std=1e-3, gyro_bias_rw_std=1e-5)
    Q = process_noise(cfg, 0.005)
    np.testing.assert_array_equal(Q, Q.T)
    assert np.min(np.linalg.eigvalsh(Q)) > -1e-20
    assert Q[3, 3] == pytest.approx(0.028**2 * 0.005**2)
    assert Q[6, 6] == pytest.approx(0.0024**2 * 0.005**2)
    assert Q[12, 12] == pytest.approx(1e-10 * 0.005)


def test_update_with_a_perfect_fix_changes_nothing_but_shrinks_p() -> None:
    rng = np.random.default_rng(1)
    A = rng.normal(size=(N_ERR, N_ERR))
    P = A @ A.T * 0.01 + np.eye(N_ERR) * 0.1
    x = (np.array([1.0, 2.0, 3.0]), np.ones(3), quat_normalize(np.array([1.0, 0.1, 0.0, 0.0])),
         np.zeros(3), np.zeros(3))
    x1, P1, y, S, nis = eskf_update(x, P, x[0].copy(), np.diag([4.0, 4.0, 9.0]))
    for a, b in zip(x, x1):
        np.testing.assert_allclose(a, b, atol=1e-15)
    assert nis == 0.0
    np.testing.assert_array_equal(P1, P1.T)
    assert np.all(np.diag(P1) <= np.diag(P) + 1e-15)
    assert np.min(np.linalg.eigvalsh(P1)) > 0


def test_filter_config_validation() -> None:
    d = copy.deepcopy(BASE3D)
    d["filter"] = {"accel_noise_std": 0.028, "gyro_noise_std": 0.0, "horizontal_std": 2.0, "vertical_std": 3.0}
    with pytest.raises(ConfigError):
        filter3d_from_dict(d)  # zero gyro noise would make P singular
    d["filter"]["gyro_noise_std"] = 0.0024
    d["filter"]["typo"] = 1
    with pytest.raises(ConfigError):
        filter3d_from_dict(d)


# ---------------------------------------------------------------------------
# Whole filter
# ---------------------------------------------------------------------------

def test_noise_free_sensors_keep_the_filter_on_the_truth() -> None:
    s = build_scenario3d(_cfg(BASE3D, imu__accel_noise_std=0.0, imu__gyro_noise_std=0.0,
                              position_fix__horizontal_std=0.0, position_fix__vertical_std=0.0))
    tr = s.truth
    ini = InitialEstimate3D(tr.position[0].copy(), tr.velocity[0].copy(), tr.orientation[0].copy(), 2.0, 0.5, 0.035)
    h = run_eskf(EstimatorInputs3D(s.inputs.imu, s.inputs.fixes, ini), FILTER)
    assert position_errors3(tr, h).max() < 0.01
    assert np.linalg.norm(attitude_error_vectors(tr, h), axis=1).max() < 1e-4


def test_filter_is_consistent_over_seeds() -> None:
    """Matched filter, realistic initial errors: NEES (15 DOF) and NIS (3 DOF)
    must average near their honest values. 12 seeds x 30 s at 100 Hz."""
    nees, nis = [], []
    for i in range(12):
        s = build_scenario3d(_cfg(BASE3D, seed=900 + i, timing__duration_s=30.0, timing__imu_rate_hz=100.0,
                                  imu__accel_noise_std=0.028 * np.sqrt(0.5), imu__gyro_noise_std=0.0024 * np.sqrt(0.5)))
        cfg = dataclasses.replace(FILTER, accel_noise_std=0.028 * np.sqrt(0.5), gyro_noise_std=0.0024 * np.sqrt(0.5))
        h = run_eskf(s.inputs, cfg)
        nees.append(nees3(s.truth, h).mean())
        nis.extend(h.nis[h.updated])
    assert 0.6 * 15 < np.mean(nees) < 1.5 * 15
    assert abs(np.mean(nis) - 3.0) < 5 * np.sqrt(6.0 / len(nis))  # chi^2_3: var 6


def test_eskf_corrects_a_realistic_initial_tilt_that_ruins_strapdown() -> None:
    s = build_scenario3d(_cfg(BASE3D, seed=31, timing__duration_s=60.0))
    h, dr = run_eskf(s.inputs, FILTER), run_strapdown(s.inputs)
    tilt = np.degrees(tilt_errors(s.truth, h))
    assert tilt[0] > 2.0  # starts with a ~3 deg tilt error
    assert position_errors3(s.truth, dr)[-1] > 100.0
    assert position_errors3(s.truth, h)[-1] < 5.0
    assert tilt[-1000:].mean() < 0.5  # tilt corrected to well below what it started with


def test_static_vehicle_cannot_observe_yaw_but_can_observe_tilt() -> None:
    """Standing still and level, position fixes reveal tilt (a tilt error
    leaks gravity -> drift) but not heading (rotating about vertical changes
    nothing measurable). The covariance must reflect that."""
    s = build_scenario3d(_cfg(STATIC3D, timing__duration_s=60.0, imu__accel_noise_std=0.028,
                              imu__gyro_noise_std=0.0024))
    h = run_eskf(s.inputs, FILTER)
    sd = np.sqrt(np.diagonal(h.P[-1]))
    sd0 = np.sqrt(np.diagonal(h.P[0]))
    assert sd[6] < 0.3 * sd0[6] and sd[7] < 0.3 * sd0[7]  # roll, pitch learned
    assert sd[8] > 0.9 * sd0[8]  # yaw: no information
    assert sd[14] > 0.9 * sd0[14]  # z gyro bias (yaw rate): no information


def test_biases_are_estimated_when_moving() -> None:
    ba, bg = [0.06, -0.04, 0.03], [0.004, -0.003, 0.002]
    s = build_scenario3d(_cfg(BASE3D, seed=44, timing__duration_s=120.0, timing__imu_rate_hz=100.0,
                              imu__accel_noise_std=0.02, imu__gyro_noise_std=0.0017,
                              imu__accel_bias=ba, imu__gyro_bias=bg))
    cfg = dataclasses.replace(FILTER, accel_noise_std=0.02, gyro_noise_std=0.0017,
                              accel_bias_initial_std=0.1, gyro_bias_initial_std=0.01)
    h = run_eskf(s.inputs, cfg)
    e = error_state(s.truth, h)[-1]
    sd = np.sqrt(np.diagonal(h.P[-1]))
    assert np.all(np.abs(e[9:15]) < 4 * sd[9:15])  # within the filter's own bounds
    np.testing.assert_allclose(h.gyro_bias[-1], bg, atol=0.001)  # 4x better than the 0.004 it had to learn
    np.testing.assert_allclose(h.accel_bias[-1], ba, atol=0.03)


def test_outage_grows_uncertainty_and_recovers() -> None:
    s = build_scenario3d(_cfg(BASE3D, seed=12, timing__duration_s=60.0, timing__imu_rate_hz=100.0,
                              imu__accel_noise_std=0.02, imu__gyro_noise_std=0.0017, outages_s=[[20.0, 40.0]]))
    cfg = dataclasses.replace(FILTER, accel_noise_std=0.02, gyro_noise_std=0.0017)
    h = run_eskf(s.inputs, cfg)
    t = h.t_ns / 1e9
    psd = np.sqrt(h.P[:, 0, 0])
    k_before, k_end, k_after = np.searchsorted(t, [19.99, 39.99, 50.0])
    assert psd[k_end] > 2 * psd[k_before]
    assert psd[k_after] < 0.6 * psd[k_end]
    assert not h.updated[(t > 20.0) & (t < 40.0)].any()


def test_run_eskf_accepts_only_estimator_inputs() -> None:
    import inspect

    params = list(inspect.signature(run_eskf).parameters)
    assert params[:2] == ["inputs", "cfg"]
    assert {f.name for f in dataclasses.fields(EstimatorInputs3D)} == {"imu", "fixes", "initial"}


def test_tilt_and_heading_metrics_separate_correctly() -> None:
    """A pure heading error on a banked vehicle is zero tilt; a pure roll
    error on a level vehicle is zero heading error."""
    from aerotrace.geometry import quat_from_euler
    from aerotrace.types3d import NavHistory3D

    s = build_scenario3d(_cfg(STATIC3D, timing__duration_s=0.02))
    n = s.truth.t_ns.size
    banked = quat_from_euler(0.3, -0.1, 0.5)
    truth = dataclasses.replace(s.truth, orientation=np.tile(banked, (n, 1)))

    def est(q):
        return NavHistory3D("x", s.truth.t_ns, s.truth.position, s.truth.velocity, np.tile(q, (n, 1)))

    yawed = quat_multiply(quat_exp(np.array([0.0, 0.0, 0.1])), banked)  # rotate about WORLD vertical
    np.testing.assert_allclose(tilt_errors(truth, est(yawed)), 0.0, atol=1e-7)
    np.testing.assert_allclose(heading_errors(truth, est(yawed)), -0.1, atol=1e-12)
    level = dataclasses.replace(s.truth, orientation=np.tile([1.0, 0, 0, 0], (n, 1)))
    rolled = quat_from_euler(0.05, 0.0, 0.0)
    np.testing.assert_allclose(tilt_errors(level, est(rolled)), 0.05, atol=1e-12)
    np.testing.assert_allclose(heading_errors(level, est(rolled)), 0.0, atol=1e-12)


def test_run_eskf3d_cli(tmp_path) -> None:
    import yaml

    from aerotrace.experiments.run_eskf3d import main

    cfg = copy.deepcopy(BASE3D)
    cfg["timing"] = {"duration_s": 25.0, "imu_rate_hz": 100.0, "fix_rate_hz": 1.0}
    cfg["imu"]["gyro_bias"] = [0.002, 0.0, 0.0]
    cfg["outages_s"] = [[10.0, 15.0]]
    cfg["filter"] = {"accel_noise_std": 0.028, "gyro_noise_std": 0.0024, "horizontal_std": 2.0, "vertical_std": 3.0}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    assert main(["--config", str(path), "--trials", "2", "--output", str(out)]) == 0
    for name in ("summary.json", "eskf3d_summary.png", "eskf3d_biases.png"):
        assert (out / name).is_file(), name
