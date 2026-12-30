"""EuRoC loader, static alignment, scenario construction and the real-data checks.

Most tests use a small synthetic recording written in the exact EuRoC ASL
format (``_write_fixture``): the vehicle rests with a known tilted attitude
(IMU x axis near vertical, as on the real MAV), known gyro/accel biases and
white noise, and the reference timestamps are deliberately *off* the IMU
grid. Tests marked ``real`` run on ``data/raw/euroc/MH_01_easy.zip`` and are
skipped when it is not present.
"""

from __future__ import annotations

import copy
import dataclasses
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from aerotrace.config import ConfigError
from aerotrace.datasets.euroc import EurocFormatError, load_euroc, resample_reference
from aerotrace.datasets.euroc_scenario import (
    build_euroc_scenario,
    euroc_config_from_dict,
    load_euroc_config,
    make_rngs_euroc,
)
from aerotrace.estimation.alignment import NotAtRestError, attitude_from_up_and_north, static_alignment
from aerotrace.estimation.eskf3d import run_eskf
from aerotrace.evaluation.metrics3d import (
    heading_errors,
    nees3,
    position_errors3,
    tilt_errors,
    vertical_heading_errors,
)
from aerotrace.geometry import (
    quat_angle_between,
    quat_conjugate,
    quat_exp,
    quat_from_euler,
    quat_log,
    quat_multiply,
    rotate,
)
from aerotrace.types3d import GRAVITY_MAGNITUDE, NavHistory3D, ReferenceTrajectory3D

REPO = Path(__file__).resolve().parents[2]
MH01 = REPO / "data" / "raw" / "euroc" / "MH_01_easy.zip"
real = pytest.mark.skipif(not MH01.is_file(), reason="EuRoC MH_01_easy.zip not downloaded")

T0 = 1_403_636_579_758_555_392  # a real EuRoC-sized timestamp (ns)
Q_TRUE = quat_from_euler(0.3, -1.2, 2.0)  # body x close to vertical, like the real IMU mount
BG = np.array([-0.003, 0.021, 0.078])
BA = np.array([-0.025, 0.137, 0.076])
P_TRUE = np.array([4.7, -1.8, 0.8])

IMU_YAML = """sensor_type: imu
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
rate_hz: 200
gyroscope_noise_density: 1.6968e-04
gyroscope_random_walk: 1.9393e-05
accelerometer_noise_density: 2.0000e-3
accelerometer_random_walk: 3.0000e-3
"""
REF_YAML = """sensor_type: visual-inertial
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
"""


def _write_fixture(root: Path, duration_s: float = 30.0, seed: int = 0) -> Path:
    """An at-rest recording in EuRoC format. Returns the folder containing mav0/."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * 200)
    t = T0 + np.arange(n, dtype=np.int64) * 5_000_000
    f_true = rotate(quat_conjugate(Q_TRUE), np.array([0.0, 0.0, GRAVITY_MAGNITUDE]))
    acc = f_true + BA + rng.normal(0, 0.03, (n, 3))
    gyr = BG + rng.normal(0, 0.003, (n, 3))
    (root / "mav0" / "imu0").mkdir(parents=True)
    (root / "mav0" / "state_groundtruth_estimate0").mkdir(parents=True)
    (root / "mav0" / "imu0" / "sensor.yaml").write_text(IMU_YAML)
    (root / "mav0" / "state_groundtruth_estimate0" / "sensor.yaml").write_text(REF_YAML)
    with open(root / "mav0" / "imu0" / "data.csv", "w") as fh:
        fh.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                 "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        for k in range(n):
            fh.write(f"{t[k]}," + ",".join(f"{x:.17g}" for x in (*gyr[k], *acc[k])) + "\n")
    # Reference: starts 1 s later, ends 1 s earlier, timestamps offset 2.5 ms
    # from the IMU grid; quaternion stored with 6 decimals as in EuRoC.
    tr = t[200:-200] + 2_500_000
    with open(root / "mav0" / "state_groundtruth_estimate0" / "data.csv", "w") as fh:
        fh.write("#timestamp, p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z [], "
                 "v_RS_R_x [m s^-1], v_RS_R_y [m s^-1], v_RS_R_z [m s^-1], b_w_RS_S_x [rad s^-1], "
                 "b_w_RS_S_y [rad s^-1], b_w_RS_S_z [rad s^-1], b_a_RS_S_x [m s^-2], b_a_RS_S_y [m s^-2], "
                 "b_a_RS_S_z [m s^-2]\n")
        row = ",".join(f"{x:.6f}" for x in (*P_TRUE, *Q_TRUE, 0.0, 0.0, 0.0, *BG, *BA))
        for tk in tr:
            fh.write(f"{tk},{row}\n")
    return root


def _zip_fixture(folder: Path, out: Path) -> Path:
    with zipfile.ZipFile(out, "w") as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder).as_posix())
    return out


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory) -> Path:
    return _write_fixture(tmp_path_factory.mktemp("euroc") / "SEQ")


def _run_cfg_dict(path: Path, **over) -> dict:
    d = {
        "seed": 7,
        "dataset": {"path": str(path), "align_start_s": 1.0, "align_s": 8.0, "end_s": None},
        "position_fix": {"rate_hz": 1.0, "horizontal_std": 1.0, "vertical_std": 1.5},
        "initial": {"position_std": 1.0, "velocity_std": 0.05, "attitude_std": 0.035},
        "outages_s": [],
        "filter": {"accel_noise_std": 0.03, "gyro_noise_std": 0.003, "horizontal_std": 1.0, "vertical_std": 1.5,
                   "accel_bias_initial_std": 0.2, "gyro_bias_initial_std": 0.003},
    }
    for k, v in over.items():
        sec, key = k.split("__")
        d[sec][key] = v
    return d


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def test_loader_columns_timestamps_and_zip_equivalence(fixture_dir: Path, tmp_path: Path) -> None:
    seq = load_euroc(fixture_dir)
    assert seq.imu.t_ns.dtype == np.int64 and seq.imu.t_ns[0] == T0  # exact, not via float64
    assert seq.imu.t_ns.size == 6000 and seq.reference.t_ns.size == 5600
    # Column order: gyro first, then accel.
    np.testing.assert_allclose(seq.imu.gyro.mean(axis=0), BG, atol=2e-4)
    f_true = rotate(quat_conjugate(Q_TRUE), np.array([0.0, 0.0, GRAVITY_MAGNITUDE]))
    np.testing.assert_allclose(seq.imu.accel.mean(axis=0), f_true + BA, atol=2e-3)
    np.testing.assert_allclose(seq.reference.orientation[0], Q_TRUE * np.sign(Q_TRUE[0]), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(seq.reference.orientation, axis=1), 1.0, atol=1e-12)
    assert seq.imu_noise.per_sample_std() == pytest.approx((2e-3 * np.sqrt(200), 1.6968e-4 * np.sqrt(200)))
    z = load_euroc(_zip_fixture(fixture_dir, tmp_path / "SEQ.zip"))
    np.testing.assert_array_equal(z.imu.t_ns, seq.imu.t_ns)
    np.testing.assert_array_equal(z.imu.accel, seq.imu.accel)
    np.testing.assert_array_equal(z.reference.position, seq.reference.position)
    assert z.name == "SEQ"


def _corrupt(src: Path, dst: Path, rel: str, fn) -> Path:
    shutil.copytree(src, dst)
    p = dst / rel
    p.write_text(fn(p.read_text()))
    return dst


def test_loader_rejects_malformed_data(fixture_dir: Path, tmp_path: Path) -> None:
    imu = "mav0/imu0/data.csv"

    def dup(text: str) -> str:
        lines = text.splitlines(keepends=True)
        return "".join(lines[:5] + [lines[4]] + lines[5:])

    cases = {
        "dup": (imu, dup),
        "cols": (imu, lambda s: s.replace("\n", ",1.0\n", 3)),
        "nan": (imu, lambda s: s.replace(s.splitlines()[3].split(",")[2], "nan", 1)),
        "extrinsics": ("mav0/imu0/sensor.yaml", lambda s: s.replace("data: [1.0, 0.0, 0.0, 0.0,",
                                                                     "data: [1.0, 0.0, 0.0, 0.1,")),
    }
    for name, (rel, fn) in cases.items():
        with pytest.raises(EurocFormatError):
            load_euroc(_corrupt(fixture_dir, tmp_path / name, rel, fn))
    missing = tmp_path / "missing"
    shutil.copytree(fixture_dir, missing)
    (missing / imu).unlink()
    with pytest.raises(EurocFormatError):
        load_euroc(missing)
    with pytest.raises(FileNotFoundError):
        load_euroc(tmp_path / "nope")


def test_resample_reference_interpolation() -> None:
    from aerotrace.datasets.euroc import RawReference

    q0 = quat_from_euler(0.1, -1.2, 0.5)
    q1 = quat_multiply(q0, quat_exp(np.array([0.0, 0.0, 0.2])))
    ref = RawReference(t_ns=np.array([T0, T0 + 10], dtype=np.int64), position=np.array([[0.0, 0, 0], [1.0, 2, 3]]),
                       orientation=np.vstack([q0, -q1]),  # opposite sign: must take the short path
                       velocity=np.zeros((2, 3)), gyro_bias=np.zeros((2, 3)), accel_bias=np.array([[0, 0, 0], [2.0, 0, 0]]))
    r = resample_reference(ref, np.array([T0, T0 + 3, T0 + 10], dtype=np.int64))
    np.testing.assert_allclose(r.position[1], [0.3, 0.6, 0.9], atol=1e-15)
    np.testing.assert_allclose(r.accel_bias[1], [0.6, 0, 0], atol=1e-15)
    rel = quat_log(quat_multiply(quat_conjugate(q0), r.orientation[1]))
    np.testing.assert_allclose(rel, [0.0, 0.0, 0.06], atol=1e-12)
    assert quat_angle_between(r.orientation[2], q1)[()] < 1e-7
    with pytest.raises(ValueError):
        resample_reference(ref, np.array([T0 - 1], dtype=np.int64))


# ---------------------------------------------------------------------------
# Static alignment
# ---------------------------------------------------------------------------

def test_triad_recovers_a_known_attitude() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = quat_from_euler(*rng.uniform(-1.4, 1.4, 3))
        up_b = rotate(quat_conjugate(q), np.array([0.0, 0.0, 1.0]))
        north_b = rotate(quat_conjugate(q), np.array([0.0, 1.0, 0.0]))
        assert quat_angle_between(attitude_from_up_and_north(up_b, north_b), q)[()] < 1e-9
        # A north direction with an "up" component changes nothing (only heading is used).
        assert quat_angle_between(attitude_from_up_and_north(up_b * 3.0, north_b + 0.5 * up_b), q)[()] < 1e-9
    with pytest.raises(ValueError):
        attitude_from_up_and_north(np.array([0, 0, 1.0]), np.array([0, 0, 2.0]))


def test_static_alignment_tilt_gyro_bias_and_accel_bias_limit() -> None:
    rng = np.random.default_rng(2)
    n = 1600
    f = rotate(quat_conjugate(Q_TRUE), np.array([0.0, 0.0, GRAVITY_MAGNITUDE]))
    gyr = BG + rng.normal(0, 0.003, (n, 3))
    al = static_alignment(f + rng.normal(0, 0.03, (n, 3)), gyr)  # no accel bias
    up_true = rotate(quat_conjugate(Q_TRUE), np.array([0.0, 0.0, 1.0]))
    assert np.degrees(np.arccos(up_true @ al.up_body)) < 0.02
    np.testing.assert_allclose(al.gyro_bias, BG, atol=4 * 0.003 / np.sqrt(n))
    # Documented limit: an accel bias appears as a tilt error of about |b_perp| / g.
    al_b = static_alignment(np.tile(f + BA, (n, 1)), gyr)
    b_perp = BA - (BA @ up_true) * up_true
    assert np.arccos(up_true @ al_b.up_body) == pytest.approx(np.linalg.norm(b_perp) / GRAVITY_MAGNITUDE, rel=0.02)


def test_static_alignment_rejects_motion() -> None:
    rng = np.random.default_rng(3)
    f = np.tile([GRAVITY_MAGNITUDE, 0.0, 0.0], (400, 1))
    with pytest.raises(NotAtRestError):
        static_alignment(f, rng.normal(0, 0.1, (400, 3)))  # rotating
    with pytest.raises(NotAtRestError):
        static_alignment(f * 1.1, np.zeros((400, 3)))  # accelerating
    with pytest.raises(ValueError):
        static_alignment(f[:, :2], np.zeros((400, 2)))


def test_static_alignment_motor_vibration_limit() -> None:
    """Resting with motors on: zero-mean vibration above the default limit.

    The default limit rejects the window; a raised limit accepts it, and the
    bias (the mean) is still recovered to its statistical precision.
    """
    rng = np.random.default_rng(4)
    n = 700  # 3.5 s at 200 Hz, as on V1_01_easy
    f = rotate(quat_conjugate(Q_TRUE), np.array([0.0, 0.0, GRAVITY_MAGNITUDE]))
    accel = f + rng.normal(0, 0.33, (n, 3))
    gyro = BG + rng.normal(0, 0.03, (n, 3))
    with pytest.raises(NotAtRestError):
        static_alignment(accel, gyro)
    al = static_alignment(accel, gyro, max_gyro_std=0.04)
    np.testing.assert_allclose(al.gyro_bias, BG, atol=4 * 0.03 / np.sqrt(n))
    with pytest.raises(NotAtRestError):  # a raised limit still rejects real rotation
        static_alignment(accel, BG + rng.normal(0, 0.1, (n, 3)), max_gyro_std=0.04)


# ---------------------------------------------------------------------------
# Scenario construction (information boundary)
# ---------------------------------------------------------------------------

def test_scenario_timing_fixes_and_initial_estimate(fixture_dir: Path) -> None:
    seq = load_euroc(fixture_dir)
    cfg = euroc_config_from_dict(_run_cfg_dict(fixture_dir), REPO)
    s = build_euroc_scenario(seq, cfg)
    # The run starts at the first IMU sample at/after the alignment window end, rebased to 0.
    a1 = seq.reference.t_ns[0] + 9_000_000_000
    assert s.t0_ns == seq.imu.t_ns[seq.imu.t_ns >= a1][0]
    assert s.inputs.imu.t_ns[0] == 0 and s.reference.t_ns[0] == 0
    np.testing.assert_array_equal(s.inputs.imu.accel, seq.imu.accel[seq.imu.t_ns >= s.t0_ns][: s.inputs.imu.t_ns.size])
    # Fixes every 200th IMU sample, residual = declared noise.
    assert np.all(np.diff(s.inputs.fixes.t_ns) == 1_000_000_000)
    res = s.inputs.fixes.position - P_TRUE
    assert np.all(np.abs(res[:, :2]) < 5 * 1.0) and np.all(np.abs(res[:, 2]) < 5 * 1.5)
    # Initial estimate: gyro bias from the alignment, zero accel bias and velocity.
    np.testing.assert_array_equal(s.inputs.initial.gyro_bias, s.alignment.gyro_bias)
    np.testing.assert_array_equal(s.inputs.initial.accel_bias, np.zeros(3))
    np.testing.assert_array_equal(s.inputs.initial.velocity, np.zeros(3))
    # Tilt from the IMU only (error ~ accel-bias effect); heading error = drawn aid error.
    h = NavHistory3D("init", np.array([0]), s.inputs.initial.position[None], np.zeros((1, 3)),
                     s.inputs.initial.orientation[None])
    r0 = ReferenceTrajectory3D(np.array([0]), s.reference.position[:1], s.reference.velocity[:1],
                               s.reference.orientation[:1])
    assert np.degrees(tilt_errors(r0, h)[0]) < 1.5
    assert abs(vertical_heading_errors(r0, h)[0]) < 4 * 0.035
    # The heading aid's error is exactly the drawn error, about world
    # vertical, and leaves the IMU-derived tilt untouched.
    z = make_rngs_euroc(cfg.seed)["initial"].normal(size=4)
    north_b = rotate(quat_conjugate(s.reference.orientation[0]), np.array([0.0, 1.0, 0.0]))
    lvl = NavHistory3D("lvl", np.array([0]), np.zeros((1, 3)), np.zeros((1, 3)),
                       attitude_from_up_and_north(s.alignment.up_body, north_b)[None])
    assert vertical_heading_errors(lvl, h)[0] == pytest.approx(-z[3] * 0.035, abs=1e-12)
    assert tilt_errors(lvl, h)[0] < 1e-9
    # Same seed -> identical; different seed -> different synthetic parts.
    s2 = build_euroc_scenario(seq, cfg)
    np.testing.assert_array_equal(s2.inputs.fixes.position, s.inputs.fixes.position)
    s3 = build_euroc_scenario(seq, dataclasses.replace(cfg, seed=8))
    assert not np.array_equal(s3.inputs.fixes.position, s.inputs.fixes.position)
    np.testing.assert_array_equal(s3.inputs.imu.accel, s.inputs.imu.accel)  # the real IMU never changes


def test_scenario_outages_and_window_checks(fixture_dir: Path) -> None:
    seq = load_euroc(fixture_dir)
    cfg = euroc_config_from_dict(_run_cfg_dict(fixture_dir), REPO)
    s = build_euroc_scenario(seq, dataclasses.replace(cfg, outages_s=((5.0, 10.0),)))
    t = s.inputs.fixes.t_ns / 1e9
    # Outage windows are half-open [start, end): the fix at exactly 10 s is kept.
    assert not np.any((t >= 5.0) & (t < 10.0)) and 10.0 in t
    assert s.fix_available.sum() == len(s.inputs.fixes)
    with pytest.raises(ValueError):
        build_euroc_scenario(seq, dataclasses.replace(cfg, end_s=500.0))
    with pytest.raises(NotAtRestError):  # alignment over a window that is not at rest
        moving = dataclasses.replace(seq, imu=dataclasses.replace(
            seq.imu, gyro=seq.imu.gyro + np.random.default_rng(0).normal(0, 0.1, seq.imu.gyro.shape)))
        build_euroc_scenario(moving, cfg)
    # The configured stillness limit reaches the alignment: raised, it accepts
    # the same vibrating window (the motors-on case).
    build_euroc_scenario(moving, dataclasses.replace(cfg, align_max_gyro_std=0.2))


def test_euroc_config_validation(tmp_path: Path) -> None:
    d = _run_cfg_dict(Path("data/x.zip"))
    cfg = euroc_config_from_dict(copy.deepcopy(d), tmp_path)
    assert cfg.path == tmp_path / "data" / "x.zip"
    bad = copy.deepcopy(d)
    bad["dataset"]["typo"] = 1
    with pytest.raises(ConfigError):
        euroc_config_from_dict(bad, tmp_path)
    bad = copy.deepcopy(d)
    bad["outages_s"] = [[5, 2]]
    with pytest.raises(ConfigError):
        euroc_config_from_dict(bad, tmp_path)
    (tmp_path / "configs").mkdir()
    p = tmp_path / "configs" / "c.yaml"
    p.write_text(yaml.safe_dump(d))
    cfg, fc = load_euroc_config(p)
    assert cfg.path == tmp_path / "data" / "x.zip" and fc.gyro_bias_initial_std == 0.003
    assert cfg.align_max_gyro_std == 0.02  # default stillness limit
    bad = copy.deepcopy(d)
    bad["dataset"]["align_max_gyro_std"] = 0.0
    with pytest.raises(ConfigError):
        euroc_config_from_dict(bad, tmp_path)
    for f in ("configs/euroc_mh01.yaml", "configs/euroc_mh01_outage.yaml"):
        assert load_euroc_config(REPO / f)[0].align_max_gyro_std == 0.02
    v1, v1_filter = load_euroc_config(REPO / "configs/euroc_v101.yaml")
    assert v1.align_max_gyro_std == 0.04
    # The second-flight check must use MH_01's filter settings unchanged.
    assert v1_filter == load_euroc_config(REPO / "configs/euroc_mh01.yaml")[1]


def test_eskf_on_fixture_stays_put_and_initial_bias_is_used(fixture_dir: Path) -> None:
    seq = load_euroc(fixture_dir)
    cfg, fc = load_euroc_config_from_dict(fixture_dir)
    s = build_euroc_scenario(seq, cfg)
    h = run_eskf(s.inputs, fc)
    # At rest with 1 Hz fixes the error stays at the level of the filter's
    # own uncertainty (about 1.3 m here), and the filter is honest about it.
    sd = np.sqrt(np.trace(h.P[:, 0:3, 0:3], axis1=1, axis2=2))
    e = position_errors3(s.reference, h)
    assert e[-1] < 3 * sd[-1] and sd[-1] < 2.0
    assert nees3(s.reference, h, slice(0, 3)).mean() < 6.0
    # The start-up calibration is accurate; afterwards, at rest, part of the
    # gyro bias is unobservable (it couples to heading), so the filter keeps
    # its prior uncertainty there and the error stays within it.
    np.testing.assert_allclose(s.alignment.gyro_bias, BG, atol=4 * 0.003 / np.sqrt(s.alignment.n_samples))
    bg_sd = np.sqrt(np.diag(h.P[-1, 12:15, 12:15]))
    assert np.all(np.abs(h.gyro_bias[-1] - BG) < 3 * bg_sd)
    # Without the start-up gyro calibration the same run is worse early on.
    no_cal = dataclasses.replace(s.inputs, initial=dataclasses.replace(s.inputs.initial, gyro_bias=None))
    h0 = run_eskf(no_cal, fc)
    k = 400  # 2 s in
    assert np.linalg.norm(h0.gyro_bias[k] - BG) > np.linalg.norm(h.gyro_bias[k] - BG)


def load_euroc_config_from_dict(path: Path):
    from aerotrace.config3d import filter3d_from_dict

    d = _run_cfg_dict(path)
    return euroc_config_from_dict(d, REPO), filter3d_from_dict({"filter": d["filter"]})


def test_initial_bias_none_equals_zero_bias() -> None:
    from test_eskf3d_robust import FILTER100, SHORT, _cfg

    from aerotrace.simulation.scenario3d import build_scenario3d
    from test_sim3d import BASE3D

    s = build_scenario3d(_cfg(BASE3D, **SHORT))
    z = dataclasses.replace(s.inputs, initial=dataclasses.replace(s.inputs.initial, accel_bias=np.zeros(3),
                                                                  gyro_bias=np.zeros(3)))
    a, b = run_eskf(s.inputs, FILTER100), run_eskf(z, FILTER100)
    np.testing.assert_array_equal(a.position, b.position)
    np.testing.assert_array_equal(a.P, b.P)


# ---------------------------------------------------------------------------
# Heading metric
# ---------------------------------------------------------------------------

def test_vertical_heading_error_is_physical_at_high_pitch() -> None:
    def hist(q):
        return NavHistory3D("x", np.array([0]), np.zeros((1, 3)), np.zeros((1, 3)), q[None])

    for pitch in (-0.1, -1.22):
        q = quat_from_euler(0.05, pitch, 0.7)
        est = quat_multiply(quat_exp(np.array([0, 0, -0.02])), q)  # 0.02 rad about world vertical
        assert vertical_heading_errors(hist(q), hist(est))[0] == pytest.approx(0.02, abs=1e-9)
    # At pitch -70 deg a rotation about body x is mostly a rotation about
    # vertical; Euler yaw misses it (books it as roll).
    q = quat_from_euler(0.0, -1.22, 0.7)
    est = quat_multiply(q, quat_exp(np.array([0.02, 0, 0])))
    up_b = rotate(quat_conjugate(q), np.array([0.0, 0.0, 1.0]))
    assert vertical_heading_errors(hist(q), hist(est))[0] == pytest.approx(-0.02 * up_b[0], rel=1e-3)
    assert abs(heading_errors(hist(q), hist(est))[0]) < 1e-9


# ---------------------------------------------------------------------------
# Real data (skipped if the dataset is not downloaded)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mh01():
    return load_euroc(MH01)


@real
def test_real_mh01_frame_conventions(mh01) -> None:
    """The conventions documented in datasets/euroc.py, re-verified on the data."""
    ref, imu = mh01.reference, mh01.imu
    sel = slice(0, ref.t_ns.size, 5)
    t = ref.t_ns[sel]
    k = np.searchsorted(imu.t_ns, t)
    on_grid = imu.t_ns[np.minimum(k, imu.t_ns.size - 1)] == t
    t, k = t[on_grid], k[on_grid]
    r = resample_reference(ref, t)
    f_w = rotate(r.orientation, imu.accel[k] - r.accel_bias)
    a_w = np.gradient(resample_reference(ref, ref.t_ns).velocity, ref.t_ns / 1e9, axis=0)[sel][on_grid]
    g = (f_w - a_w).mean(axis=0)
    assert abs(g[2] - GRAVITY_MAGNITUDE) < 0.05 and np.linalg.norm(g[:2]) < 0.05  # z-up, gravity-aligned
    # Gyro: q1 = q0 ⊗ Exp(∫(w - b) dt) over 1 s windows.
    full = resample_reference(ref, imu.t_ns[(imu.t_ns >= ref.t_ns[0]) & (imu.t_ns <= ref.t_ns[-1])])
    g_imu = imu.gyro[(imu.t_ns >= ref.t_ns[0]) & (imu.t_ns <= ref.t_ns[-1])] - full.gyro_bias
    errs = []
    for s in range(0, full.t_ns.size - 200, 2000):
        dq = np.array([1.0, 0, 0, 0])
        for j in range(s, s + 200):
            dq = quat_multiply(dq, quat_exp(0.5 * (g_imu[j] + g_imu[j + 1]) * 0.005))
        rel = quat_multiply(quat_conjugate(full.orientation[s]), full.orientation[s + 200])
        errs.append(quat_angle_between(rel, dq)[()])
    assert np.degrees(np.median(errs)) < 0.3


@real
def test_real_mh01_eskf_smoke(mh01) -> None:
    cfg, fc = load_euroc_config(REPO / "configs" / "euroc_mh01.yaml")
    s = build_euroc_scenario(mh01, cfg)
    assert abs(s.alignment.n_samples - 1600) <= 1
    np.testing.assert_allclose(s.alignment.gyro_bias, s.reference.gyro_bias[0], atol=2e-3)
    fc8 = dataclasses.replace(fc, accel_noise_std=fc.accel_noise_std * 8, gyro_noise_std=fc.gyro_noise_std * 8)
    h = run_eskf(s.inputs, fc8)
    e = position_errors3(s.reference, h)
    assert np.sqrt(np.mean(e**2)) < 2.0
    assert np.degrees(np.linalg.norm(h.gyro_bias[-1] - s.reference.gyro_bias[-1])) < 0.3


def test_run_euroc_cli_on_fixture(fixture_dir: Path, tmp_path: Path) -> None:
    from aerotrace.experiments.run_euroc import main

    (tmp_path / "configs").mkdir()
    cfgp = tmp_path / "configs" / "fx.yaml"
    cfgp.write_text(yaml.safe_dump({**_run_cfg_dict(fixture_dir), "outages_s": [[5.0, 10.0]]}))
    out = tmp_path / "out"
    assert main(["--config", str(cfgp), "--trials", "2", "--scales", "1", "2", "--workers", "1",
                 "--output", str(out)]) == 0
    for name in ("summary.json", "euroc_tuning.png", "euroc_errors.png", "euroc_overview.png"):
        assert (out / name).is_file(), name


def test_reference_check_cli_on_fixture(fixture_dir: Path, tmp_path: Path) -> None:
    import json

    from aerotrace.experiments.euroc_reference_check import main

    (tmp_path / "configs").mkdir()
    cfgp = tmp_path / "configs" / "fx.yaml"
    cfgp.write_text(yaml.safe_dump(_run_cfg_dict(fixture_dir)))
    out = tmp_path / "out"
    args = ["--configs", str(cfgp), "--trials", "1", "--scales", "1", "--workers", "1", "--out", str(out)]
    with pytest.raises(ValueError, match="too short"):  # ~19 s run, default 20 s settling
        main(args)
    assert main([*args, "--settle-s", "5"]) == 0
    res = json.loads((out / "summary.json").read_text())["configs"]["fx"]["by_scale"]["1"]
    assert np.isfinite(res["nees9_raw"]) and np.isfinite(res["nees9_corrected"])
    # Camera-measured offset: a zero offset must reproduce the raw score exactly.
    cam = tmp_path / "cam.json"
    cam.write_text(json.dumps({"sequences": {fixture_dir.name: {"body_offset_deg": [0.0, 0.0, 0.0]}}}))
    assert main([*args, "--settle-s", "5", "--camera-check", str(cam)]) == 0
    res = json.loads((out / "summary.json").read_text())["configs"]["fx"]["by_scale"]["1"]
    assert res["nees9_camera_corrected"] == pytest.approx(res["nees9_raw"], rel=1e-12)
    cam.write_text(json.dumps({"sequences": {"OTHER": {"body_offset_deg": [0.0, 0.0, 0.0]}}}))
    with pytest.raises(ValueError, match="no camera offset"):
        main([*args, "--settle-s", "5", "--camera-check", str(cam)])
