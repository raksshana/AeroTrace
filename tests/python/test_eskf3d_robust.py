"""3D robustness: outliers, bursts, chi^2_3 gating and lockout recovery in the ESKF."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aerotrace.config import ConfigError
from aerotrace.config3d import FilterConfig3D, config3d_from_dict, filter3d_from_dict
from aerotrace.estimation.eskf3d import eskf_update, initial_covariance, measurement_noise3, run_eskf
from aerotrace.estimation.linear_kf import chi2_3dof_cdf, chi2_3dof_quantile
from aerotrace.evaluation.metrics3d import position_errors3
from aerotrace.simulation.scenario3d import STREAM_ORDER_3D, build_scenario3d, make_rngs3d
from aerotrace.simulation.stress3d import add_outlier_burst3d
from aerotrace.types3d import EstimatorInputs3D, PositionFixStream3D

from test_sim3d import BASE3D

FILTER = FilterConfig3D(accel_noise_std=0.028, gyro_noise_std=0.0024, horizontal_std=2.0, vertical_std=3.0)
SHORT = {"timing__duration_s": 30.0, "timing__imu_rate_hz": 100.0, "imu__accel_noise_std": 0.02,
         "imu__gyro_noise_std": 0.0017}
FILTER100 = dataclasses.replace(FILTER, accel_noise_std=0.02, gyro_noise_std=0.0017)


def _cfg(d: dict[str, Any], **top: Any):
    d = copy.deepcopy(d)
    for path, value in top.items():
        *keys, last = path.split("__")
        node = d
        for k in keys:
            node = node.setdefault(k, {})
        node[last] = value
    return config3d_from_dict(d)


def _offset(s, rows, offset) -> EstimatorInputs3D:
    f = s.inputs.fixes
    pos = np.array(f.position)
    pos[rows] += offset
    return EstimatorInputs3D(s.inputs.imu, PositionFixStream3D(f.t_ns, pos), s.inputs.initial)


def _fix_rows(h, s):
    return np.searchsorted(h.t_ns, s.inputs.fixes.t_ns)


# ---------------------------------------------------------------------------
# chi^2 with 3 DOF
# ---------------------------------------------------------------------------

def test_chi2_3dof_quantile_known_values_and_inverse() -> None:
    assert chi2_3dof_quantile(0.95) == pytest.approx(7.814728, abs=1e-6)  # standard table value
    assert chi2_3dof_quantile(0.999) == pytest.approx(16.266236, abs=1e-6)
    for p in (0.01, 0.5, 0.9, 0.99, 0.9999):
        assert chi2_3dof_cdf(chi2_3dof_quantile(p)) == pytest.approx(p, abs=1e-13)
    # Monte Carlo sanity: the CDF matches sums of three squared normals.
    z = np.random.default_rng(3).normal(size=(200_000, 3))
    x = np.sum(z**2, axis=1)
    for q in (1.0, 4.0, 10.0):
        assert np.mean(x <= q) == pytest.approx(chi2_3dof_cdf(q), abs=0.004)


# ---------------------------------------------------------------------------
# Simulation: outliers and bursts
# ---------------------------------------------------------------------------

def test_zero_outlier_prob_and_new_streams_change_nothing() -> None:
    a = build_scenario3d(_cfg(BASE3D))
    b = build_scenario3d(_cfg(BASE3D, position_fix__outlier_std=20.0))
    np.testing.assert_array_equal(a.all_fixes.position, b.all_fixes.position)
    assert not b.fix_is_outlier.any()
    old = np.random.SeedSequence(77).spawn(6)  # streams that existed before outliers/stress were appended
    new = make_rngs3d(77)
    for name, ss in zip(STREAM_ORDER_3D[:6], old):
        assert new[name].normal(size=3).tolist() == np.random.default_rng(ss).normal(size=3).tolist()


def test_outlier_fraction_and_nesting() -> None:
    def mask(p):
        return build_scenario3d(_cfg(BASE3D, timing__duration_s=2000.0, timing__imu_rate_hz=10.0,
                                     timing__fix_rate_hz=10.0, position_fix__outlier_prob=p,
                                     position_fix__outlier_std=20.0)).fix_is_outlier
    lo, hi = mask(0.1), mask(0.3)
    assert abs(lo.mean() - 0.1) < 5 * np.sqrt(0.09 / lo.size)
    assert np.all(hi[lo])


def test_burst3d_is_horizontal_consecutive_and_reproducible() -> None:
    s = build_scenario3d(_cfg(BASE3D, outages_s=[[6.0, 8.0]]))
    b = add_outlier_burst3d(s, 5.0, 3, 8.0)
    d = b.all_fixes.position - s.all_fixes.position
    hit = np.flatnonzero(np.any(np.abs(d) > 1e-9, axis=1))
    np.testing.assert_array_equal(s.all_fixes.t_ns[hit] // 1_000_000_000, [5, 8, 9])
    np.testing.assert_allclose(d[hit, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(d[hit], axis=1), 8.0)
    np.testing.assert_array_equal(b.fix_is_outlier, np.isin(np.arange(d.shape[0]), hit))
    b2 = add_outlier_burst3d(build_scenario3d(_cfg(BASE3D, outages_s=[[6.0, 8.0]])), 5.0, 3, 8.0)
    np.testing.assert_array_equal(b.all_fixes.position, b2.all_fixes.position)


# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------

def test_rejected_fix_is_exactly_like_a_missing_fix() -> None:
    s = build_scenario3d(_cfg(BASE3D, **SHORT))
    j = 8
    bad = _offset(s, [j], [500.0, -300.0, 100.0])
    keep = np.arange(len(s.inputs.fixes)) != j
    f = s.inputs.fixes
    removed = EstimatorInputs3D(s.inputs.imu, PositionFixStream3D(f.t_ns[keep], f.position[keep]), s.inputs.initial)
    g, ref = run_eskf(bad, FILTER100, gate=True), run_eskf(removed, FILTER100)
    k = _fix_rows(g, s)[j]
    assert g.rejected[k] and not g.updated[k] and g.rejected.sum() == 1
    assert g.nis[k] > chi2_3dof_quantile(0.999)
    np.testing.assert_array_equal(g.position, ref.position)
    np.testing.assert_array_equal(g.P, ref.P)


def test_gate_false_rejection_rate_and_nis_without_outliers() -> None:
    nis, rej, n = [], 0, 0
    for i in range(15):
        s = build_scenario3d(_cfg(BASE3D, seed=300 + i, **SHORT))
        g = run_eskf(s.inputs, FILTER100, gate=True)
        avail = g.updated | g.rejected
        nis.extend(g.nis[avail])
        rej += int(g.rejected.sum())
        n += int(avail.sum())
    assert abs(np.mean(nis) - 3.0) < 5 * np.sqrt(6.0 / len(nis))
    assert rej / n < 0.01  # design 0.001


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------

def _replay_decisions(nis: np.ndarray, threshold: float, n: int) -> tuple[list, list, list]:
    """Reference implementation of the suspend-mode decision rule, applied to
    the recorded pre-update NIS of each received fix."""
    upd, rej, rec = [], [], []
    streak, suspended = 0, False
    for d2 in nis:
        if suspended and d2 <= threshold:
            suspended = False
        if suspended:
            upd.append(True), rej.append(False), rec.append(True)
        elif d2 > threshold:
            streak += 1
            if streak >= n:
                suspended, streak = True, 0
                upd.append(True), rej.append(False), rec.append(True)
            else:
                upd.append(False), rej.append(True), rec.append(False)
        else:
            streak = 0
            upd.append(True), rej.append(False), rec.append(False)
    return upd, rej, rec


@pytest.mark.parametrize("shift", [60.0, 15.0])
def test_suspend_mode_follows_its_decision_rule_exactly(shift: float) -> None:
    """Every fix from index 6 on is shifted (a sudden, persistent jump). Each
    accept / reject / suspend decision must match the stated rule replayed on
    the recorded NIS values, and the first suspension must start at fix 8."""
    s = build_scenario3d(_cfg(BASE3D, **SHORT))
    m = len(s.inputs.fixes)
    h = run_eskf(_offset(s, list(range(6, m)), [shift, 0.0, 0.0]), FILTER100, gate=True, recovery_after=3,
                 recovery_mode="suspend")
    r = _fix_rows(h, s)
    upd, rej, rec = _replay_decisions(h.nis[r], chi2_3dof_quantile(0.999), 3)
    np.testing.assert_array_equal(h.updated[r], upd)
    np.testing.assert_array_equal(h.rejected[r], rej)
    np.testing.assert_array_equal(h.recovered[r], rec)
    if shift == 60.0:  # far outside the gate: two rejections, then suspension at the 3rd
        assert h.rejected[r[6]] and h.rejected[r[7]] and h.recovered[r[8]]
    # (15 m: the gate absorbs the shift without needing recovery; the replay
    # above still checks every decision.)


def test_accepted_fix_resets_the_streak() -> None:
    s = build_scenario3d(_cfg(BASE3D, **SHORT))
    h = run_eskf(_offset(s, [6, 7, 9, 10], [500.0, 0.0, 0.0]), FILTER100, gate=True, recovery_after=3)
    assert not h.recovered.any() and h.rejected.sum() == 4


def test_recovery_without_streaks_equals_the_gated_filter() -> None:
    s = build_scenario3d(_cfg(BASE3D, **SHORT))
    inp = _offset(s, [5, 12], [500.0, 0.0, 0.0])
    g = run_eskf(inp, FILTER100, gate=True)
    for mode in ("suspend", "reset_pv", "reset_full"):
        h = run_eskf(inp, FILTER100, gate=True, recovery_after=2, recovery_mode=mode)
        assert not h.recovered.any()
        np.testing.assert_array_equal(h.position, g.position)
        np.testing.assert_array_equal(h.P, g.P)


def test_reset_full_mode_updates_from_the_initial_covariance() -> None:
    s = build_scenario3d(_cfg(BASE3D, **SHORT))
    m = len(s.inputs.fixes)
    inp = _offset(s, list(range(6, m)), [500.0, 0.0, 0.0])
    h = run_eskf(inp, FILTER100, gate=True, recovery_after=3, recovery_mode="reset_full")
    g = run_eskf(inp, FILTER100, gate=True)  # identical up to fix 8's prediction
    k = _fix_rows(h, s)[8]
    assert h.recovered[k]
    x_pred = (g.position[k], g.velocity[k], g.orientation[k], g.accel_bias[k], g.gyro_bias[k])
    x1, P1, *_ = eskf_update(x_pred, initial_covariance(inp, FILTER100), inp.fixes.position[8],
                             measurement_noise3(FILTER100))
    np.testing.assert_allclose(h.position[k], x1[0], atol=1e-10)
    np.testing.assert_allclose(h.P[k], P1, atol=1e-12)


def test_invalid_robustness_arguments() -> None:
    s = build_scenario3d(_cfg(BASE3D, timing__duration_s=2.0))
    with pytest.raises(ValueError):
        run_eskf(s.inputs, FILTER, recovery_after=3)  # needs the gate
    with pytest.raises(ValueError):
        run_eskf(s.inputs, FILTER, gate=True, recovery_after=3, recovery_mode="nope")
    d = copy.deepcopy(BASE3D)
    d["filter"] = {"accel_noise_std": 0.028, "gyro_noise_std": 0.0024, "horizontal_std": 2.0, "vertical_std": 3.0,
                   "gate_recovery_after": 0}
    with pytest.raises(ConfigError):
        filter3d_from_dict(d)


def test_suspend_escapes_burst_lockout_where_gate_and_reset_fail() -> None:
    """The measured 3D finding in miniature: 5 x 12 m burst at t = 5 s."""
    locked = {"gate": 0, "suspend": 0}
    for i in range(10):
        s = add_outlier_burst3d(build_scenario3d(_cfg(BASE3D, seed=20261219 + i, timing__duration_s=60.0)),
                                5.0, 5, 12.0)
        fc = FILTER
        locked["gate"] += position_errors3(s.truth, run_eskf(s.inputs, fc, gate=True))[-1] > 10
        locked["suspend"] += position_errors3(
            s.truth, run_eskf(s.inputs, fc, gate=True, recovery_after=5, recovery_mode="suspend"))[-1] > 10
    assert locked["gate"] >= 2
    assert locked["suspend"] == 0



# ---------------------------------------------------------------------------
# Huber down-weighting
# ---------------------------------------------------------------------------

HUBER_K = float(np.sqrt(chi2_3dof_quantile(0.95)))


def test_huber_k_is_the_chi2_3dof_95_point_and_config_default() -> None:
    assert HUBER_K == pytest.approx(2.7955, abs=1e-4)
    assert FILTER.huber_prob == 0.95
    d = copy.deepcopy(BASE3D)
    d["filter"] = {"accel_noise_std": 0.028, "gyro_noise_std": 0.0024, "horizontal_std": 2.0, "vertical_std": 3.0,
                   "huber_prob": 0.9}
    assert filter3d_from_dict(d).huber_prob == 0.9
    d["filter"]["huber_prob"] = 1.0
    with pytest.raises(ConfigError):
        filter3d_from_dict(d)


def test_huber_with_huge_k_is_exactly_the_plain_filter() -> None:
    s = build_scenario3d(_cfg(BASE3D, **SHORT))
    inp = _offset(s, [5], [40.0, 0.0, 0.0])
    h, ref = run_eskf(inp, FILTER100, huber_k=1e9), run_eskf(inp, FILTER100)
    np.testing.assert_array_equal(h.position, ref.position)
    np.testing.assert_array_equal(h.P, ref.P)
    np.testing.assert_array_equal(h.nis, ref.nis)
    r = _fix_rows(h, s)
    assert np.all(h.weight[r] == 1.0) and np.isnan(np.delete(h.weight, r)).all()
    assert np.all(ref.weight[r] == 1.0)


def test_huber_weight_rule_and_update_with_inflated_noise() -> None:
    """A 40 m outlier at fix 8: weight = k / sqrt(NIS), and the update is the
    ordinary ESKF update with noise R / w from the same predicted state."""
    s = build_scenario3d(_cfg(BASE3D, **SHORT))
    inp = _offset(s, [8], [40.0, 0.0, 0.0])
    h = run_eskf(inp, FILTER100, huber_k=HUBER_K)
    r = _fix_rows(h, s)
    k = r[8]
    assert h.nis[k] > 50.0
    w = HUBER_K / np.sqrt(h.nis[k])
    assert h.weight[k] == pytest.approx(w, rel=1e-12)
    assert h.updated[r].all() and not h.rejected.any()
    # Weights obey the rule at every fix (nominal NIS is what is recorded).
    d = np.sqrt(h.nis[r])
    np.testing.assert_allclose(h.weight[r], np.minimum(1.0, HUBER_K / d), rtol=1e-12)
    # The state predicted to fix 8 comes from the same Huber filter fed only
    # fixes 0-7; fix 8 must then be the ordinary ESKF update with R / w.
    first8 = EstimatorInputs3D(inp.imu, PositionFixStream3D(inp.fixes.t_ns[:8], inp.fixes.position[:8]), inp.initial)
    pred = run_eskf(first8, FILTER100, huber_k=HUBER_K)
    ref = run_eskf(inp, FILTER100)
    pred_plain = run_eskf(first8, FILTER100)
    x_pred = (pred.position[k], pred.velocity[k], pred.orientation[k], pred.accel_bias[k], pred.gyro_bias[k])
    R = measurement_noise3(FILTER100)
    x1, P1, _, S_nom, nis_nom = eskf_update(x_pred, pred.P[k], inp.fixes.position[8], R / w)
    np.testing.assert_allclose(h.position[k], x1[0], atol=1e-10)
    np.testing.assert_allclose(h.P[k], P1, atol=1e-12)
    np.testing.assert_allclose(h.S[k], S_nom - R / w + R, atol=1e-12)
    # The outlier pulls the estimate far less than in the plain filter.
    pull_h = np.linalg.norm(h.position[k] - pred.position[k])
    pull_ref = np.linalg.norm(ref.position[k] - pred_plain.position[k])
    assert pull_h < 0.5 * pull_ref


def test_huber_on_clean_data_downweights_about_5_percent() -> None:
    w_all = []
    for i in range(15):
        s = build_scenario3d(_cfg(BASE3D, seed=300 + i, **SHORT))
        h = run_eskf(s.inputs, FILTER100, huber_k=HUBER_K)
        w_all.extend(h.weight[_fix_rows(h, s)])
    w_all = np.array(w_all)
    frac = np.mean(w_all < 1.0)
    assert abs(frac - 0.05) < 4 * np.sqrt(0.05 * 0.95 / w_all.size)
    assert w_all.mean() > 0.98


def test_invalid_huber_arguments() -> None:
    s = build_scenario3d(_cfg(BASE3D, timing__duration_s=2.0))
    with pytest.raises(ValueError):
        run_eskf(s.inputs, FILTER, gate=True, huber_k=HUBER_K)
    with pytest.raises(ValueError):
        run_eskf(s.inputs, FILTER, huber_k=0.0)


def test_lockout_study3d_cli(tmp_path: Path) -> None:
    import yaml

    from aerotrace.experiments.lockout_study3d import main

    cfg = copy.deepcopy(BASE3D)
    cfg["timing"] = {"duration_s": 25.0, "imu_rate_hz": 100.0, "fix_rate_hz": 1.0}
    cfg["outages_s"] = [[12.0, 16.0]]
    cfg["filter"] = {"accel_noise_std": 0.028, "gyro_noise_std": 0.0024, "horizontal_std": 2.0, "vertical_std": 3.0}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    assert main(["--stress-config", str(path), "--normal-config", str(path), "--trials", "2", "--bursts", "5:3:8",
                 "--prob", "0", "0.2", "--outlier-std", "20", "--workers", "2", "--output", str(out)]) == 0
    for name in ("stress.json", "normal_std20.json", "lockout3d_stress.png", "lockout3d_normal.png"):
        assert (out / name).is_file(), name
