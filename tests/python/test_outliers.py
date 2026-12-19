"""Outlier injection and innovation-gating tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from aerotrace.config import ConfigError, FilterConfig, config_from_dict, filter_config_from_dict
from aerotrace.estimation import run_gated_kalman_filter, run_kalman_filter
from aerotrace.estimation.linear_kf import chi2_2dof_quantile
from aerotrace.simulation import build_scenario
from aerotrace.types import EstimatorInputs, PositionFixStream

FILTER = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0)


def _build(d: dict[str, Any]):
    return build_scenario(config_from_dict(d))


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def test_zero_outlier_prob_changes_nothing(base_config_dict: dict[str, Any]) -> None:
    a = _build(base_config_dict)
    d = copy.deepcopy(base_config_dict)
    d["position_fix"]["outlier_std"] = 20.0  # irrelevant while prob = 0
    b = _build(d)
    np.testing.assert_array_equal(a.all_fixes.position, b.all_fixes.position)
    assert not b.fix_is_outlier.any()


def test_outlier_fraction_and_size(base_config_dict: dict[str, Any]) -> None:
    d = base_config_dict
    d["timing"] = {"duration_s": 2000.0, "imu_rate_hz": 10.0, "fix_rate_hz": 10.0}  # 20001 fixes
    d["position_fix"] = {"noise_std": 0.0, "outlier_prob": 0.1, "outlier_std": 20.0}
    s = _build(d)
    m = len(s.all_fixes)
    frac = s.fix_is_outlier.mean()
    assert abs(frac - 0.1) < 5 * np.sqrt(0.1 * 0.9 / m)
    err = s.all_fixes.position - s.truth.position[np.searchsorted(s.truth.t_ns, s.all_fixes.t_ns)]
    np.testing.assert_array_equal(err[~s.fix_is_outlier], 0.0)  # noise_std = 0
    n = s.fix_is_outlier.sum()
    assert abs(err[s.fix_is_outlier].std(ddof=1) / 20.0 - 1) < 5 / np.sqrt(2 * 2 * n)


def test_outlier_sets_are_nested_across_probabilities(base_config_dict: dict[str, Any]) -> None:
    def mask(p: float) -> np.ndarray:
        d = copy.deepcopy(base_config_dict)
        d["position_fix"].update(outlier_prob=p, outlier_std=20.0)
        return _build(d).fix_is_outlier

    lo, hi = mask(0.1), mask(0.3)
    assert np.all(hi[lo])  # every outlier at p=0.1 is also one at p=0.3


def test_outlier_flags_never_reach_the_estimator(base_config_dict: dict[str, Any]) -> None:
    import dataclasses

    assert {f.name for f in dataclasses.fields(EstimatorInputs)} == {"imu", "fixes", "initial"}
    assert {f.name for f in dataclasses.fields(PositionFixStream)} == {"t_ns", "position"}


@pytest.mark.parametrize("prob", [-0.1, 1.5])
def test_invalid_outlier_prob_rejected(base_config_dict: dict[str, Any], prob: float) -> None:
    base_config_dict["position_fix"]["outlier_prob"] = prob
    with pytest.raises(ConfigError):
        config_from_dict(base_config_dict)


# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------

def test_chi2_quantile_closed_form() -> None:
    # chi^2_2 CDF = 1 - exp(-x/2)  =>  quantile = -2 ln(1 - p).
    for p in (0.5, 0.95, 0.999):
        x = chi2_2dof_quantile(p)
        assert 1 - np.exp(-x / 2) == pytest.approx(p, rel=1e-12)
    assert chi2_2dof_quantile(0.999) == pytest.approx(13.8155, abs=1e-4)


def test_rejected_fix_is_exactly_like_a_missing_fix(base_config_dict: dict[str, Any]) -> None:
    """Corrupt one fix by 500 m: the gated filter must reject it, and its whole
    history must equal the plain filter run with that fix removed."""
    s = _build(base_config_dict)
    fixes = s.inputs.fixes
    j = 7
    pos = np.array(fixes.position)
    pos[j] += [500.0, -500.0]
    bad = EstimatorInputs(s.inputs.imu, PositionFixStream(fixes.t_ns, pos), s.inputs.initial)
    keep = np.arange(len(fixes)) != j
    removed = EstimatorInputs(
        s.inputs.imu, PositionFixStream(fixes.t_ns[keep], fixes.position[keep]), s.inputs.initial)

    g = run_gated_kalman_filter(bad, FILTER)
    ref = run_kalman_filter(removed, FILTER)
    k = int(np.searchsorted(g.t_ns, fixes.t_ns[j]))
    assert g.rejected[k] and not g.updated[k]
    assert g.rejected.sum() == 1
    np.testing.assert_array_equal(g.x, ref.x)
    np.testing.assert_array_equal(g.P, ref.P)
    assert g.nis[k] > chi2_2dof_quantile(0.999)


def test_gate_off_equals_plain_filter_when_nothing_is_rejected(base_config_dict: dict[str, Any]) -> None:
    s = _build(base_config_dict)
    loose = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0, innovation_gate_prob=1 - 1e-15)
    g, p = run_gated_kalman_filter(s.inputs, loose), run_kalman_filter(s.inputs, FILTER)
    assert not g.rejected.any()
    np.testing.assert_array_equal(g.x, p.x)


def test_false_rejection_rate_and_nis_without_outliers(base_config_dict: dict[str, Any]) -> None:
    """No outliers, honest filter: NIS ~ chi^2_2 (mean 2) and the 0.999 gate
    wrongly rejects ~0.1% of good fixes. 200 seeds x 21 fixes = 4200 fixes."""
    nis, rej, n = [], 0, 0
    for i in range(200):
        d = copy.deepcopy(base_config_dict)
        d["seed"] = 11000 + i
        g = run_gated_kalman_filter(_build(d).inputs, FILTER)
        avail = g.updated | g.rejected
        nis.extend(g.nis[avail])
        rej += int(g.rejected.sum())
        n += int(avail.sum())
    nis = np.array(nis)
    assert abs(nis.mean() - 2.0) < 5 * 2.0 / np.sqrt(nis.size)  # chi^2_2 std = 2
    assert rej / n < 0.005  # design value 0.001; generous upper bound


def test_gate_widens_after_an_outage(base_config_dict: dict[str, Any]) -> None:
    """A long outage grows P, so S grows (measured: ~2.8x after this 30 s
    outage). The same 11 m disagreement is therefore rejected in steady
    state (NIS ~ 121/4.9 ~ 25 > 13.8) but accepted right after the outage
    (NIS ~ 121/13.4 ~ 9 < 13.8)."""
    d = base_config_dict
    d["timing"]["duration_s"] = 60.0
    d["outages_s"] = [[20.0, 50.0]]
    s = _build(d)
    S_ns = 1_000_000_000

    def run_with_offset(t_s: int):
        fixes = s.inputs.fixes
        pos = np.array(fixes.position)
        j = int(np.searchsorted(fixes.t_ns, t_s * S_ns))
        pos[j] += [11.0, 0.0]
        inp = EstimatorInputs(s.inputs.imu, PositionFixStream(fixes.t_ns, pos), s.inputs.initial)
        g = run_gated_kalman_filter(inp, FILTER)
        return g, int(np.searchsorted(g.t_ns, t_s * S_ns))

    g_before, k_before = run_with_offset(19)
    g_after, k_after = run_with_offset(50)
    assert g_after.S[k_after, 0, 0] > 2 * g_before.S[k_before, 0, 0]
    assert g_before.rejected[k_before]
    assert g_after.updated[k_after]


def test_gating_rescues_accuracy_and_honesty(base_config_dict: dict[str, Any]) -> None:
    from aerotrace.experiments.outlier_sweep import run_outlier_sweep

    d = base_config_dict
    d["timing"]["duration_s"] = 60.0
    res = run_outlier_sweep(config_from_dict(d), FILTER, [0.1], 20.0, trials=20)
    est = res["levels"][0]["estimators"]
    plain, gated = est["Plain KF"], est["Gated KF"]
    assert gated["rmse_m"]["mean"] < 0.6 * plain["rmse_m"]["mean"]
    assert plain["mean_nees"]["mean"] > 10.0
    assert gated["mean_nees"]["mean"] < 8.0
    assert gated["detection_rate"] > 0.8
    assert gated["false_rejection_rate"] < 0.01


def test_gate_prob_config_validation(base_config_dict: dict[str, Any]) -> None:
    base_config_dict["filter"] = {"accel_noise_std": 0.05, "position_noise_std": 2.0,
                                  "innovation_gate_prob": 1.0}
    with pytest.raises(ConfigError):
        filter_config_from_dict(base_config_dict)


def test_outlier_sweep_cli(tmp_path: Path, base_config_dict: dict[str, Any]) -> None:
    from aerotrace.experiments.outlier_sweep import main

    cfg = base_config_dict
    cfg["timing"]["duration_s"] = 10.0
    cfg["outages_s"] = [[4.0, 7.0]]
    cfg["filter"] = {"accel_noise_std": 0.05, "position_noise_std": 2.0}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    assert main(["--config", str(path), "--prob", "0", "0.2", "--trials", "2", "--output", str(out)]) == 0
    for name in ("sweep.json", "example.npz", "outlier_summary.png", "outlier_example.png"):
        assert (out / name).is_file(), name
    sweep = json.loads((out / "sweep.json").read_text())
    assert [lv["outlier_prob"] for lv in sweep["levels"]] == [0.0, 0.2]
