"""Gate-lockout remedies: recovery after N rejections, and Huber down-weighting."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from aerotrace.config import ConfigError, FilterConfig, config_from_dict, filter_config_from_dict
from aerotrace.estimation import (
    run_gated_kalman_filter,
    run_huber_kalman_filter,
    run_kalman_filter,
    run_recovery_kalman_filter,
)
from aerotrace.estimation.kalman_2d import ConstantVelocityModel, measurement_noise
from aerotrace.estimation.linear_kf import chi2_2dof_quantile, replay
from aerotrace.evaluation import position_errors
from aerotrace.simulation import build_scenario, make_rngs
from aerotrace.simulation.stress import add_outlier_burst
from aerotrace.types import EstimatorInputs, PositionFixStream

FILTER = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0)


def _build(d: dict[str, Any]):
    return build_scenario(config_from_dict(d))


def _offset_fixes(s, rows: list[int], offset: tuple[float, float]) -> EstimatorInputs:
    f = s.inputs.fixes
    pos = np.array(f.position)
    pos[rows] += offset
    return EstimatorInputs(s.inputs.imu, PositionFixStream(f.t_ns, pos), s.inputs.initial)


def _rows(h, s) -> np.ndarray:
    return np.searchsorted(h.t_ns, s.inputs.fixes.t_ns)


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------

def test_recovery_fires_on_the_nth_consecutive_failure(base_config_dict: dict[str, Any]) -> None:
    """All fixes from index 5 on are 500 m off: with N = 3, fixes 5 and 6 are
    rejected and fix 7 triggers the reset and is applied."""
    s = _build(base_config_dict)
    m = len(s.inputs.fixes)
    inp = _offset_fixes(s, list(range(5, m)), (500.0, 0.0))
    h = run_recovery_kalman_filter(inp, FILTER, recovery_after=3)
    r = _rows(h, s)
    assert h.rejected[r[5]] and h.rejected[r[6]]
    assert h.recovered[r[7]] and h.updated[r[7]] and not h.rejected[r[7]]
    assert h.weight[r[5]] == 0.0 and h.weight[r[7]] == 1.0
    assert not h.recovered[: r[7]].any()
    # The reset uses the start-up covariance: right before fix 7's update, P = P0,
    # so the update must equal a plain update from (x_pred, P0).
    assert h.label == "Gated KF + recovery (N=3)"


def test_recovery_reset_is_to_the_initial_covariance(base_config_dict: dict[str, Any]) -> None:
    from aerotrace.estimation.linear_kf import update_step

    s = _build(base_config_dict)
    m = len(s.inputs.fixes)
    inp = _offset_fixes(s, list(range(5, m)), (500.0, 0.0))
    h = run_recovery_kalman_filter(inp, FILTER, recovery_after=3)
    g = run_gated_kalman_filter(inp, FILTER)  # identical up to fix 7's prediction
    k = _rows(h, s)[7]
    res = update_step(g.x[k], np.array(s.inputs.initial.P0), inp.fixes.position[7],
                      measurement_noise(2.0), ConstantVelocityModel.H)
    np.testing.assert_allclose(h.x[k], res.x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(h.P[k], res.P, rtol=0, atol=1e-12)


def test_an_accepted_fix_resets_the_streak(base_config_dict: dict[str, Any]) -> None:
    """Bad, bad, good, bad, bad with N = 3: never three failures in a row."""
    s = _build(base_config_dict)
    inp = _offset_fixes(s, [5, 6, 8, 9], (500.0, 0.0))
    h = run_recovery_kalman_filter(inp, FILTER, recovery_after=3)
    assert not h.recovered.any()
    assert h.rejected.sum() == 4


def test_recovery_without_lockout_equals_the_gated_filter(base_config_dict: dict[str, Any]) -> None:
    s = _build(base_config_dict)
    inp = _offset_fixes(s, [5, 9], (500.0, 0.0))  # isolated outliers: no streak
    g = run_gated_kalman_filter(inp, FILTER)
    h = run_recovery_kalman_filter(inp, FILTER, recovery_after=2)
    assert not h.recovered.any()
    np.testing.assert_array_equal(h.x, g.x)
    np.testing.assert_array_equal(h.P, g.P)


# ---------------------------------------------------------------------------
# Huber
# ---------------------------------------------------------------------------

def test_huber_weights_follow_the_formula(base_config_dict: dict[str, Any]) -> None:
    s = _build(base_config_dict)
    inp = _offset_fixes(s, [5, 9], (30.0, -10.0))
    h = run_huber_kalman_filter(inp, FILTER)
    r = _rows(h, s)
    k = np.sqrt(chi2_2dof_quantile(FILTER.huber_prob))
    np.testing.assert_allclose(h.weight[r], np.minimum(1.0, k / np.sqrt(h.nis[r])), rtol=1e-12)
    assert h.updated[r].all() and not h.rejected.any()
    assert h.weight[r[5]] < 0.3  # the 30 m outlier counts much less
    assert np.isnan(h.weight[~np.isin(np.arange(h.t_ns.size), r)]).all()


def test_huber_with_a_huge_threshold_is_the_plain_filter(base_config_dict: dict[str, Any]) -> None:
    s = _build(base_config_dict)
    loose = dataclasses.replace(FILTER, huber_prob=1 - 1e-15)  # k ~ 8.3: no fix exceeds it
    h, p = run_huber_kalman_filter(s.inputs, loose), run_kalman_filter(s.inputs, FILTER)
    assert np.all(h.weight[_rows(h, s)] == 1.0)
    np.testing.assert_array_equal(h.x, p.x)
    np.testing.assert_array_equal(h.P, p.P)


def test_huber_influence_is_bounded(base_config_dict: dict[str, Any]) -> None:
    """Plain KF: a 10x larger outlier moves the estimate 10x more. Huber: the
    move saturates - the defining property of a bounded-influence estimator."""
    s = _build(base_config_dict)
    ref = run_kalman_filter(s.inputs, FILTER)

    def shift(fn, size: float) -> float:
        h = fn(_offset_fixes(s, [10], (size, 0.0)), FILTER)
        k = _rows(h, s)[10]
        return float(np.linalg.norm(h.x[k, :2] - ref.x[k, :2]))

    assert shift(run_kalman_filter, 5000.0) / shift(run_kalman_filter, 500.0) == pytest.approx(10, rel=0.01)
    hub_small, hub_big = shift(run_huber_kalman_filter, 500.0), shift(run_huber_kalman_filter, 5000.0)
    assert hub_big < 1.1 * hub_small
    assert hub_big < 5.0  # metres; a plain update would move ~2000 m


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_replay_rejects_invalid_combinations(base_config_dict: dict[str, Any]) -> None:
    s = _build(base_config_dict)
    args = (s.inputs.imu, s.inputs.fixes, s.inputs.initial.x0, s.inputs.initial.P0,
            ConstantVelocityModel(0.05), measurement_noise(2.0), "x")
    with pytest.raises(ValueError):
        replay(*args, recovery_after=3)  # recovery needs a gate
    with pytest.raises(ValueError):
        replay(*args, gate_threshold=13.8, recovery_after=0)
    with pytest.raises(ValueError):
        replay(*args, gate_threshold=13.8, huber_k=2.0)  # hard and soft at once


@pytest.mark.parametrize("bad", [{"gate_recovery_after": 0}, {"gate_recovery_after": 2.5},
                                 {"gate_recovery_after": True}, {"huber_prob": 1.0}])
def test_lockout_config_validation(base_config_dict: dict[str, Any], bad: dict) -> None:
    base_config_dict["filter"] = {"accel_noise_std": 0.05, "position_noise_std": 2.0, **bad}
    with pytest.raises(ConfigError):
        filter_config_from_dict(base_config_dict)


# ---------------------------------------------------------------------------
# Stress burst
# ---------------------------------------------------------------------------

def test_burst_offsets_consecutive_received_fixes_only(base_config_dict: dict[str, Any]) -> None:
    d = base_config_dict
    d["outages_s"] = [[6.0, 8.0]]  # fixes at t = 6, 7 s are not received
    s = _build(d)
    b = add_outlier_burst(s, 5.0, 3, 8.0)
    diff = b.all_fixes.position - s.all_fixes.position
    hit = np.flatnonzero(np.any(diff != 0.0, axis=1))
    np.testing.assert_array_equal(s.all_fixes.t_ns[hit], np.array([5, 8, 9]) * 1_000_000_000)
    np.testing.assert_allclose(np.linalg.norm(diff[hit], axis=1), 8.0)
    np.testing.assert_allclose(diff[hit], np.broadcast_to(diff[hit[0]], diff[hit].shape), atol=1e-12)  # one offset
    np.testing.assert_array_equal(b.fix_is_outlier, np.isin(np.arange(diff.shape[0]), hit))
    np.testing.assert_array_equal(b.inputs.fixes.position, b.all_fixes.position[s.fix_available])
    np.testing.assert_array_equal(b.inputs.imu.accel, s.inputs.imu.accel)
    b2 = add_outlier_burst(_build(d), 5.0, 3, 8.0)
    np.testing.assert_array_equal(b2.all_fixes.position, b.all_fixes.position)  # reproducible


def test_new_stress_stream_does_not_change_existing_streams() -> None:
    old = np.random.SeedSequence(123).spawn(5)
    new = make_rngs(123)
    for name, ss in zip(("imu", "position_fix", "initial", "bias_walk", "outliers"), old):
        assert new[name].normal(size=3).tolist() == np.random.default_rng(ss).normal(size=3).tolist()


def test_remedies_escape_lockout_on_the_burst_stress_test(base_config_dict: dict[str, Any]) -> None:
    """The plain gate locks out on some runs of a 5 x 8 m burst at t = 5 s;
    recovery (N = 3) and Huber must not lock out on any of them."""
    from aerotrace.experiments.lockout_study import run_stress

    d = copy.deepcopy(base_config_dict)
    d["timing"]["duration_s"] = 60.0
    filters = {"Gated KF": run_gated_kalman_filter,
               "Rec": lambda i, f: run_recovery_kalman_filter(i, f, recovery_after=3),
               "Huber KF": run_huber_kalman_filter}
    res = run_stress(config_from_dict(d), FILTER, filters, trials=20, start_s=5.0, count=5, magnitude_m=8.0)
    est = res["estimators"]
    assert est["Gated KF"]["lockout_rate"] >= 0.1
    assert est["Rec"]["lockout_rate"] == 0.0
    assert est["Huber KF"]["lockout_rate"] == 0.0


def test_lockout_study_cli(tmp_path: Path, base_config_dict: dict[str, Any]) -> None:
    from aerotrace.experiments.lockout_study import main

    cfg = base_config_dict
    cfg["timing"]["duration_s"] = 30.0
    cfg["filter"] = {"accel_noise_std": 0.05, "position_noise_std": 2.0}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    assert main(["--stress-config", str(path), "--normal-config", str(path), "--trials", "2",
                 "--burst-counts", "3", "--prob", "0", "0.2", "--outlier-std", "20",
                 "--output", str(out)]) == 0
    for name in ("stress.json", "normal_std20.json", "lockout_stress.png", "lockout_normal.png",
                 "lockout_example.png"):
        assert (out / name).is_file(), name
