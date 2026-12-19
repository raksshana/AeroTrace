"""Accelerometer-bias tests: the bias pathway and its effect on the unchanged filter."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from aerotrace.config import FilterConfig, config_from_dict
from aerotrace.estimation import run_dead_reckoning, run_kalman_filter
from aerotrace.experiments.bias_sweep import bias_vector, main, run_bias_sweep
from aerotrace.simulation import build_scenario
from aerotrace.types import EstimatorInputs, InitialEstimate

FILTER = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0)


def test_bias_vector_direction() -> None:
    np.testing.assert_allclose(bias_vector(0.02, 0.0), (0.02, 0.0), atol=1e-15)
    np.testing.assert_allclose(bias_vector(0.02, 90.0), (0.0, 0.02), atol=1e-15)
    assert np.hypot(*bias_vector(0.05, 30.0)) == pytest.approx(0.05)


def test_dead_reckoning_bias_drift_is_half_b_t_squared(base_config_dict: dict[str, Any]) -> None:
    """With no noise, a stationary platform and exact init, a constant bias b
    produces exactly p_err(t) = 1/2 b t^2 - the analytic signature of bias."""
    d = base_config_dict
    d["trajectory"] = {"components": []}  # stationary
    d["imu"] = {"noise_std": 0.0, "bias": [0.03, -0.01]}
    s = build_scenario(config_from_dict(d))
    x0 = np.r_[s.truth.position[0], s.truth.velocity[0]]
    inp = EstimatorInputs(s.inputs.imu, s.inputs.fixes, InitialEstimate(x0, s.inputs.initial.P0))
    dr = run_dead_reckoning(inp, FILTER)
    t = s.truth.t[:, None]
    np.testing.assert_allclose(dr.position - s.truth.position, 0.5 * np.array([0.03, -0.01]) * t**2, atol=1e-9)


def test_reported_covariance_is_independent_of_bias(base_config_dict: dict[str, Any]) -> None:
    """Linear KF: P depends on model and measurement *timing*, not data values."""
    d0 = copy.deepcopy(base_config_dict)
    d0["outages_s"] = [[5.0, 12.0]]
    d1 = copy.deepcopy(d0)
    d1["imu"]["bias"] = [0.05, 0.05]
    p0 = run_kalman_filter(build_scenario(config_from_dict(d0)).inputs, FILTER).P
    p1 = run_kalman_filter(build_scenario(config_from_dict(d1)).inputs, FILTER).P
    np.testing.assert_array_equal(p0, p1)


def test_bias_makes_unchanged_filter_overconfident(base_config_dict: dict[str, Any]) -> None:
    """Zero bias: mean NEES during the outage ~ 4. Large bias: far above 4.

    The bias-free bounds use 30 seeds (std of mean NEES ~ sqrt(8/30) = 0.52,
    so a +-2 band is ~ 4 sigma). For b = 0.05 m/s^2 the measured outage NEES is
    in the thousands, so a threshold of 50 is a very conservative check.
    """
    d = base_config_dict
    d["timing"]["duration_s"] = 60.0
    d["outages_s"] = [[30.0, 50.0]]
    cfg = config_from_dict(d)
    res = run_bias_sweep(cfg, FILTER, [0.0, 0.05], direction_deg=30.0, trials=30)
    zero, big = (lv["estimators"]["Kalman filter"] for lv in res["levels"])
    assert abs(zero["mean_nees_outage"]["mean"] - 4.0) < 2.0
    assert big["mean_nees_outage"]["mean"] > 50.0
    assert big["containment_95_outage"]["mean"] < 0.5
    # Same reported sigma at both levels, but much larger actual error with bias.
    assert zero["reported_sigma_at_outage_end_m"] == big["reported_sigma_at_outage_end_m"]
    assert big["error_at_outage_end_m"]["mean"] > 3 * zero["error_at_outage_end_m"]["mean"]


def test_error_decomposition_predicts_outage_end_error(base_config_dict: dict[str, Any]) -> None:
    """e(T) ~ e_p(start) + e_v(start) T + 1/2 b T^2 explains the outage error.
    The residual is the accelerometer white noise integrated over the outage."""
    d = base_config_dict
    d["timing"]["duration_s"] = 60.0
    d["outages_s"] = [[30.0, 50.0]]
    res = run_bias_sweep(config_from_dict(d), FILTER, [0.05], direction_deg=30.0, trials=20)
    k = res["levels"][0]["estimators"]["Kalman filter"]
    assert k["predicted_error_at_outage_end_m"]["mean"] == pytest.approx(
        k["error_at_outage_end_m"]["mean"], rel=0.05
    )


def test_sweep_cli_writes_outputs(tmp_path: Path, base_config_dict: dict[str, Any]) -> None:
    cfg = base_config_dict
    cfg["timing"]["duration_s"] = 10.0
    cfg["outages_s"] = [[4.0, 7.0]]
    cfg["filter"] = {"accel_noise_std": 0.05, "position_noise_std": 2.0}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    assert main(["--config", str(path), "--bias", "0", "0.02", "--trials", "2", "--output", str(out)]) == 0
    for name in ("sweep.json", "ensemble.npz", "bias_timeseries.png", "bias_summary.png"):
        assert (out / name).is_file(), name
    sweep = json.loads((out / "sweep.json").read_text())
    assert [lv["bias_magnitude_mps2"] for lv in sweep["levels"]] == [0.0, 0.02]
    assert sweep["filter"]["accel_noise_std"] == 0.05  # filter config unchanged by the sweep


def test_sweep_requires_an_outage(base_config_dict: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="outage"):
        run_bias_sweep(config_from_dict(base_config_dict), FILTER, [0.0], 0.0, 1)
