"""Drifting-bias tests: the simulated random walk, and filter honesty under drift."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from aerotrace.config import FilterConfig, config_from_dict
from aerotrace.estimation import run_bias_kalman_filter
from aerotrace.simulation import build_scenario
from aerotrace.simulation.sensors import simulate_bias

FILTER = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0, bias_initial_std=0.05)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

def test_zero_drift_gives_constant_bias(base_config_dict: dict[str, Any]) -> None:
    base_config_dict["imu"]["bias"] = [0.03, -0.01]
    s = build_scenario(config_from_dict(base_config_dict))
    np.testing.assert_array_equal(s.truth.accel_bias, np.tile([0.03, -0.01], (s.truth.t_ns.size, 1)))


def test_random_walk_increment_statistics() -> None:
    """Increments must be N(0, sigma^2 dt) per axis, independent across axes."""
    t_ns = np.arange(200_001, dtype=np.int64) * 10_000_000  # 100 Hz
    sigma, dt = 0.01, 0.01
    b = simulate_bias(t_ns, (0.02, -0.01), sigma, np.random.default_rng(3))
    np.testing.assert_array_equal(b[0], [0.02, -0.01])
    inc = np.diff(b, axis=0)
    n = inc.shape[0]
    expected_std = sigma * np.sqrt(dt)
    assert np.all(np.abs(inc.mean(axis=0)) < 5 * expected_std / np.sqrt(n))
    assert np.all(np.abs(inc.std(axis=0, ddof=1) / expected_std - 1) < 5 / np.sqrt(2 * n))
    assert abs(np.corrcoef(inc.T)[0, 1]) < 5 / np.sqrt(n)


def test_drift_uses_its_own_random_stream(base_config_dict: dict[str, Any]) -> None:
    """Turning drift on must not change the white noise, the fixes or the initial estimate."""
    a = build_scenario(config_from_dict(base_config_dict))
    d = copy.deepcopy(base_config_dict)
    d["imu"]["bias_rw_std"] = 0.01
    b = build_scenario(config_from_dict(d))
    np.testing.assert_array_equal(a.all_fixes.position, b.all_fixes.position)
    np.testing.assert_array_equal(a.inputs.initial.x0, b.inputs.initial.x0)
    # accel = truth + bias + noise; the noise part is identical.
    np.testing.assert_allclose(
        a.inputs.imu.accel - a.truth.acceleration - a.truth.accel_bias,
        b.inputs.imu.accel - b.truth.acceleration - b.truth.accel_bias,
        atol=1e-15,
    )
    assert not np.allclose(b.truth.accel_bias, b.truth.accel_bias[0])


def test_drifting_bias_enters_the_measurement(base_config_dict: dict[str, Any]) -> None:
    d = base_config_dict
    d["imu"] = {"noise_std": 0.0, "bias": [0.0, 0.0], "bias_rw_std": 0.02}
    s = build_scenario(config_from_dict(d))
    np.testing.assert_allclose(s.inputs.imu.accel - s.truth.acceleration, s.truth.accel_bias, atol=1e-15)


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def _six_state_nees(d: dict[str, Any], params: FilterConfig, runs: int, seed0: int) -> np.ndarray:
    rng = np.random.default_rng(seed0)
    vals = []
    for i in range(runs):
        dd = copy.deepcopy(d)
        dd["seed"] = seed0 + i
        dd["imu"]["bias"] = rng.normal(0.0, params.bias_initial_std, size=2).tolist()
        s = build_scenario(config_from_dict(dd))
        est = run_bias_kalman_filter(s.inputs, params)
        xt = np.c_[s.truth.position, s.truth.velocity, s.truth.accel_bias]
        e = est.x - xt
        vals.append(np.einsum("ni,ni->n", e, np.linalg.solve(est.P, e[:, :, None])[:, :, 0]))
    return np.mean(vals, axis=0)


def test_matched_drift_model_is_consistent(base_config_dict: dict[str, Any]) -> None:
    """Bias drawn from the prior, then drifting with the filter's own intensity:
    the model is matched (up to the O(dt) hold-vs-continuous difference), so
    the 6-state NEES must average 6. Band: +-3.29 sqrt(12/R), R = 100."""
    d = base_config_dict
    d["timing"]["duration_s"] = 20.0
    d["outages_s"] = [[8.0, 14.0]]
    d["imu"]["bias_rw_std"] = 0.01
    params = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0,
                          bias_initial_std=0.05, bias_rw_std=0.01)
    runs = 100
    mean_nees = _six_state_nees(d, params, runs, 9000)
    half = 3.29 * np.sqrt(12 / runs)
    for k in (0, 500, 799, 1399, 1400, 2000):
        assert abs(mean_nees[k] - 6.0) < half, f"6-state NEES {mean_nees[k]:.2f} at step {k}"


def test_constant_model_becomes_overconfident_under_drift(base_config_dict: dict[str, Any]) -> None:
    """Same data, but the filter assumes a constant bias: NEES far above 6."""
    d = base_config_dict
    d["timing"]["duration_s"] = 60.0
    d["outages_s"] = [[40.0, 50.0]]
    d["imu"]["bias_rw_std"] = 0.01
    mean_nees = _six_state_nees(d, FILTER, 30, 9500)
    assert mean_nees[4999] > 30.0  # end of the outage


def test_drift_sweep_cli(tmp_path: Path, base_config_dict: dict[str, Any]) -> None:
    from aerotrace.experiments.drift_sweep import main

    cfg = base_config_dict
    cfg["timing"]["duration_s"] = 10.0
    cfg["outages_s"] = [[4.0, 7.0]]
    cfg["filter"] = {"accel_noise_std": 0.05, "position_noise_std": 2.0}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    assert main(["--config", str(path), "--drift", "0", "0.01", "--trials", "2", "--output", str(out)]) == 0
    for name in ("sweep.json", "ensemble.npz", "tracking_example.npz",
                 "drift_comparison.png", "drift_summary.png", "drift_tracking.png"):
        assert (out / name).is_file(), name
    sweep = json.loads((out / "sweep.json").read_text())
    assert [lv["drift_mps2_per_sqrt_s"] for lv in sweep["levels"]] == [0.0, 0.01]
    assert set(sweep["levels"][0]["estimators"]) == {
        "Plain KF", "Bias KF, constant model", "Bias KF, drift model"}
