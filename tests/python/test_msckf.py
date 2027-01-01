"""MSCKF: chi-squared quantiles, triangulation, feature Jacobians, null-space
projection, clone bookkeeping, the simulated camera, and end-to-end
accuracy and honesty on a short simulated flight."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from aerotrace.config import ConfigError
from aerotrace.config_vision import camera_sim_from_dict, load_msckf_sim_config, msckf_from_dict
from aerotrace.estimation.eskf3d import N_ERR, error_transition
from aerotrace.estimation.linear_kf import chi2_2dof_quantile, chi2_3dof_quantile
from aerotrace.estimation.msckf import (
    MsckfConfig,
    _augment,
    _Clone,
    _feature_rows,
    _Gate,
    chi2_quantile,
    constrain_feature_jacobians,
    constrain_transition,
    feature_jacobians,
    run_msckf,
    triangulate,
)
from aerotrace.estimation.strapdown import run_strapdown
from aerotrace.evaluation.metrics3d import nees3, position_errors3
from aerotrace.experiments.run_msckf_sim import no_fixes
from aerotrace.geometry import quat_exp, quat_multiply, quat_to_rotmat
from aerotrace.simulation.camera3d import R_BC_FORWARD, CameraSimConfig, simulate_camera
from aerotrace.simulation.scenario3d import build_scenario3d
from aerotrace.types3d import GRAVITY_W, CameraFeatureStream

REPO = Path(__file__).resolve().parents[2]
CFG = REPO / "configs" / "msckf_sim.yaml"
RNG = np.random.default_rng(7)


def _random_quat(rng: np.random.Generator) -> np.ndarray:
    return quat_exp(rng.normal(0.0, 0.6, 3))


def _short_scenario(duration_s: float, seed: int | None = None):
    c = load_msckf_sim_config(CFG)
    sc = c.scenario
    sc = dataclasses.replace(sc, timing=dataclasses.replace(sc.timing, duration_s=duration_s),
                             seed=sc.seed if seed is None else seed)
    return c, build_scenario3d(sc)


# --------------------------------------------------------------------------- chi-squared

def test_chi2_quantile_matches_closed_forms_and_tables() -> None:
    for p in (0.5, 0.95, 0.99, 0.999):
        assert chi2_quantile(2, p) == pytest.approx(chi2_2dof_quantile(p), rel=1e-9)
        assert chi2_quantile(3, p) == pytest.approx(chi2_3dof_quantile(p), rel=1e-9)
    assert chi2_quantile(1, 0.95) == pytest.approx(3.841458820694124, rel=1e-9)  # 1.96^2
    assert chi2_quantile(10, 0.99) == pytest.approx(23.209251158954356, rel=1e-8)  # table value
    assert chi2_quantile(57, 0.99) == pytest.approx(84.733, rel=1e-4)  # table value (series/fraction switch)
    assert chi2_quantile(150, 0.025) == pytest.approx(117.98, rel=1e-4)


# --------------------------------------------------------------------------- geometry

def _views(rng: np.random.Generator, m: int, p_f: np.ndarray):
    """m camera poses scattered around the origin, all looking roughly at p_f."""
    R_WC, p_WC = [], []
    for _ in range(m):
        c = rng.normal(0.0, 1.0, 3)
        z = (p_f - c) / np.linalg.norm(p_f - c)
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
        R = np.column_stack([x, np.cross(z, x), z]) @ quat_to_rotmat(quat_exp(rng.normal(0, 0.05, 3)))
        R_WC.append(R)
        p_WC.append(c)
    R_WC, p_WC = np.array(R_WC), np.array(p_WC)
    pc = np.einsum("mji,mj->mi", R_WC, p_f - p_WC)
    return R_WC, p_WC, pc[:, :2] / pc[:, 2:]


def test_triangulation_exact_without_noise_and_refuses_parallel_rays() -> None:
    p_f = np.array([2.0, 15.0, 3.0])
    R_WC, p_WC, xy = _views(RNG, 5, p_f)
    np.testing.assert_allclose(triangulate(R_WC, p_WC, xy, MsckfConfig()), p_f, atol=1e-9)
    # same camera centre, different orientations: pure rotation, no parallax
    same = np.repeat(p_WC[:1], 5, axis=0)
    pc = np.einsum("mji,mj->mi", R_WC, p_f - same)
    assert triangulate(R_WC, same, pc[:, :2] / pc[:, 2:], MsckfConfig()) is None
    # point behind the cameras: refused
    assert triangulate(R_WC, p_WC, xy, MsckfConfig(max_depth_m=1.0)) is None


def test_feature_jacobians_match_numerical_derivatives() -> None:
    rng = np.random.default_rng(3)
    m = 4
    q = [_random_quat(rng) for _ in range(m)]
    R_WB = np.array([quat_to_rotmat(x) for x in q])
    p_WB = rng.normal(0.0, 1.0, (m, 3))
    R_BC = quat_to_rotmat(_random_quat(rng)) @ R_BC_FORWARD
    p_BC = np.array([0.05, -0.02, 0.1])
    # place the point in front of every camera
    fwd = np.einsum("mij,j->mi", R_WB @ R_BC, [0.0, 0.0, 1.0]).mean(axis=0)
    p_f = p_WB.mean(axis=0) + 20.0 * fwd / np.linalg.norm(fwd)
    z0, Hc, Hf = feature_jacobians(R_WB, p_WB, R_BC, p_BC, p_f)
    assert np.all(np.einsum("mji,mj->mi", R_WB @ R_BC, p_f - p_WB - R_WB @ p_BC)[:, 2] > 0)
    eps = 1e-6
    for j in range(m):
        for a in range(6):
            zs = []
            for sgn in (1.0, -1.0):
                d = np.zeros(6)
                d[a] = sgn * eps
                Rp, pp = R_WB.copy(), p_WB.copy()
                pp[j] = p_WB[j] + d[:3]
                Rp[j] = quat_to_rotmat(quat_multiply(q[j], quat_exp(d[3:])))
                zs.append(feature_jacobians(Rp, pp, R_BC, p_BC, p_f)[0][j])
            np.testing.assert_allclose(Hc[j, :, a], (zs[0] - zs[1]) / (2 * eps), rtol=1e-6, atol=1e-8)
        for a in range(3):
            d = np.zeros(3)
            d[a] = eps
            num = (feature_jacobians(R_WB, p_WB, R_BC, p_BC, p_f + d)[0][j]
                   - feature_jacobians(R_WB, p_WB, R_BC, p_BC, p_f - d)[0][j]) / (2 * eps)
            np.testing.assert_allclose(Hf[j, :, a], num, rtol=1e-6, atol=1e-8)


def test_null_space_residual_vanishes_for_consistent_clones_and_detects_a_pose_error() -> None:
    rng = np.random.default_rng(5)
    calib = CameraSimConfig().calibration()
    p_f = np.array([30.0, 1.0, 2.0])
    poses = [(np.array([0.0, 0.4 * i, 0.1 * i]), quat_exp(rng.normal(0, 0.02, 3))) for i in range(4)]
    clones = [_Clone(i, p, q, p.copy(), quat_to_rotmat(q)) for i, (p, q) in enumerate(poses)]
    obs = []
    for c in clones:
        R = quat_to_rotmat(c.q)
        pc = calib.R_BC.T @ (R.T @ (p_f - c.p) - calib.p_BC)
        obs.append((c.cid, pc[:2] / pc[2], None))
    col = {c.cid: i for i, c in enumerate(clones)}
    P = np.eye(N_ERR + 6 * len(clones)) * 1e-8  # clones known to 0.1 mm / 0.1 mrad
    sigma = 1.0 / calib.intrinsics.fx
    g = _Gate()
    r_o, H_o = _feature_rows(obs, clones, col, P, (calib,), sigma, MsckfConfig(), g, 0)
    assert r_o.shape == (2 * 4 - 3,) and H_o.shape == (5, P.shape[0])
    assert np.max(np.abs(r_o)) < 1e-9
    assert np.all(H_o[:, :N_ERR] == 0.0)  # constraints act on the clones only
    # move one clone by 1 m across the line of sight (~15 px at 30 m): the projected residual must see it
    c2 = clones[2]
    clones[2] = _Clone(2, c2.p + np.array([0.0, 0.0, 1.0]), c2.q, c2.p_lin + np.array([0.0, 0.0, 1.0]), c2.R_lin)
    g2 = _Gate()
    out = _feature_rows(obs, clones, col, P, (calib,), sigma, MsckfConfig(gate_prob=0.999999), g2, 0)
    assert g2.d2[0] > 50.0 and out is None


def _skew(a: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def _yaw_direction(p: np.ndarray, v: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Error-state change (15) from rotating the world by a unit angle about gravity."""
    n = np.zeros(N_ERR)
    n[0:3], n[3:6], n[6:9] = -_skew(p) @ GRAVITY_W, -_skew(v) @ GRAVITY_W, R.T @ GRAVITY_W
    return n


def test_constrained_transition_carries_the_heading_direction_exactly() -> None:
    rng = np.random.default_rng(11)
    q0, w, dt = quat_exp(rng.normal(size=3)), rng.normal(0, 0.5, 3), 0.005
    q1 = quat_multiply(q0, quat_exp(w * dt))
    F = error_transition(q0, q1, rng.normal(size=3), rng.normal(size=3), w, dt)
    # linearization points that differ from what F was built at (as after an update)
    old = (rng.normal(size=3), rng.normal(size=3), quat_to_rotmat(quat_multiply(q0, quat_exp(rng.normal(0, 0.05, 3)))))
    new = (rng.normal(size=3), rng.normal(size=3), quat_to_rotmat(q1))
    assert np.max(np.abs(F @ _yaw_direction(*old) - _yaw_direction(*new))) > 1e-2  # unconstrained F breaks it
    Fc = constrain_transition(F, old, new, dt)
    np.testing.assert_allclose(Fc @ _yaw_direction(*old), _yaw_direction(*new), atol=1e-12)
    shift = np.zeros((N_ERR, 3))
    shift[0:3] = np.eye(3)
    np.testing.assert_allclose(Fc @ shift, shift, atol=1e-15)  # a world shift stays a world shift
    changed = np.argwhere(np.abs(Fc - F) > 0)
    assert set(map(tuple, changed)) <= {(r, c) for r in range(9) for c in range(6, 9)}  # only the attitude columns


def _feature_case(rng: np.random.Generator, lin_offset: float) -> tuple[list[_Clone], list, CameraSimConfig]:
    calib = CameraSimConfig().calibration()
    p_f = np.array([12.0, 1.0, 2.0])
    clones, obs = [], []
    for i in range(5):
        p, q = np.array([0.0, 0.5 * i, 0.1 * i]), quat_exp(rng.normal(0, 0.05, 3))
        # the pose estimate when the clone was taken (before later updates moved it)
        p_lin = p + rng.normal(0, lin_offset, 3)
        R_lin = quat_to_rotmat(quat_multiply(q, quat_exp(rng.normal(0, lin_offset, 3))))
        clones.append(_Clone(i, p, q, p_lin, R_lin))
        pc = calib.R_BC.T @ (quat_to_rotmat(q).T @ (p_f - p) - calib.p_BC)
        obs.append((i, pc[:2] / pc[2] + rng.normal(0, 1.0 / 458, 2), None))
    return clones, obs, calib


def test_constrained_camera_updates_carry_no_heading_or_position_information() -> None:
    """A world rotation about gravity, or a world shift, of the clones' linearization
    points must be invisible to the projected camera rows (H_o N = 0); without the
    constraint the rows leak heading information whenever clones were updated
    after they were taken."""
    rng = np.random.default_rng(3)
    clones, obs, calib = _feature_case(rng, lin_offset=0.02)
    col = {c.cid: i for i, c in enumerate(clones)}
    P = np.eye(N_ERR + 6 * len(clones)) * 1e-2
    N_yaw = np.zeros(P.shape[0])
    N_shift = np.zeros((P.shape[0], 3))
    N_shift[0:3] = np.eye(3)
    for i, c in enumerate(clones):
        c0 = N_ERR + 6 * i
        N_yaw[c0:c0 + 3], N_yaw[c0 + 3:c0 + 6] = -_skew(c.p_lin) @ GRAVITY_W, c.R_lin.T @ GRAVITY_W
        N_shift[c0:c0 + 3] = np.eye(3)
    sigma = 1.0 / calib.intrinsics.fx
    leak = {}
    for oc in (True, False):
        mc = MsckfConfig(gate_prob=1 - 1e-12, observability_constrained=oc)
        _, H_o = _feature_rows(obs, clones, col, P, (calib,), sigma, mc, _Gate(), 0)
        scale = np.abs(H_o).max() * np.abs(N_yaw).max()
        leak[oc] = np.abs(H_o @ N_yaw).max() / scale
        assert np.abs(H_o @ N_shift).max() < 1e-12 * np.abs(H_o).max()
    assert leak[True] < 1e-12
    assert leak[False] > 1e-4


def test_constraint_changes_nothing_when_clones_were_never_corrected() -> None:
    """At the linearization point the true Jacobians already satisfy the
    constraint, so the adjustment must be a no-op there."""
    rng = np.random.default_rng(4)
    clones, _, calib = _feature_case(rng, lin_offset=0.0)
    R = np.array([quat_to_rotmat(c.q) for c in clones])
    p = np.array([c.p for c in clones])
    p_f = np.array([12.0, 1.0, 2.0])
    _, Hc, Hf = feature_jacobians(R, p, calib.R_BC, calib.p_BC, p_f)
    Hc2, Hf2 = constrain_feature_jacobians(Hc, p, R, p_f)
    np.testing.assert_allclose(Hc2, Hc, atol=1e-9 * np.abs(Hc).max())
    np.testing.assert_allclose(Hf2, Hf, atol=1e-9 * np.abs(Hf).max())


def test_augment_copies_the_pose_block_into_the_clone() -> None:
    A = RNG.normal(size=(N_ERR, N_ERR))
    P = A @ A.T
    Pa = _augment(P)
    pose = [0, 1, 2, 6, 7, 8]
    assert Pa.shape == (N_ERR + 6, N_ERR + 6)
    np.testing.assert_array_equal(Pa[N_ERR:, N_ERR:], P[np.ix_(pose, pose)])
    np.testing.assert_array_equal(Pa[:N_ERR, N_ERR:], P[:, pose])
    np.testing.assert_array_equal(Pa, Pa.T)


# --------------------------------------------------------------------------- simulated camera

def test_simulated_camera_observations_reproject_and_tracks_restart_after_loss() -> None:
    c, s = _short_scenario(6.0)
    cam = dataclasses.replace(c.camera, pixel_std=0.0, track_loss_prob=0.0)
    feats, L = simulate_camera(s.truth, cam, 11)
    assert feats.t_ns[1] - feats.t_ns[0] == 50_000_000  # 20 Hz
    calib = cam.calibration()
    k = 40
    i = int(np.searchsorted(s.truth.t_ns, feats.t_ns[k]))
    R_WC = quat_to_rotmat(s.truth.orientation[i]) @ calib.R_BC
    p_WC = s.truth.position[i] + quat_to_rotmat(s.truth.orientation[i]) @ calib.p_BC
    # every observation is exactly the projection of some landmark
    pc = (L - p_WC) @ R_WC
    proj = pc[:, :2] / pc[:, 2:]
    for xy in feats.xy[k][:20]:
        assert np.min(np.linalg.norm(proj - xy, axis=1)) < 1e-12
    # no loss: a track continues while visible; with loss, tracks are shorter
    lost, _ = simulate_camera(s.truth, dataclasses.replace(cam, track_loss_prob=0.3), 11, landmarks=L)

    def mean_len(fs: CameraFeatureStream) -> float:
        _, counts = np.unique(np.concatenate(fs.ids), return_counts=True)
        return float(counts.mean())

    assert mean_len(lost) < 0.5 * mean_len(feats)
    # landmarks keep their clearance from the path
    d = np.min(np.linalg.norm(L[:, None, :] - s.truth.position[::50][None], axis=2), axis=1)
    assert d.min() >= cam.clearance_m - 1e-9


def test_feature_stream_validation() -> None:
    t = np.array([0, 10], dtype=np.int64)
    ids = (np.array([1, 2], dtype=np.int64), np.array([1], dtype=np.int64))
    xy = (np.zeros((2, 2)), np.zeros((1, 2)))
    CameraFeatureStream(t, ids, xy)
    with pytest.raises(ValueError, match="duplicate"):
        CameraFeatureStream(t, (np.array([1, 1], dtype=np.int64), ids[1]), xy)
    with pytest.raises(ValueError, match="one ids/xy"):
        CameraFeatureStream(t, ids[:1], xy[:1])
    right = (np.array([[0.1, 0.2], [np.nan, np.nan]]), np.zeros((1, 2)))
    assert CameraFeatureStream(t, ids, xy, xy_right=right).xy_right is not None
    with pytest.raises(ValueError, match="entirely NaN"):
        CameraFeatureStream(t, ids, xy, xy_right=(np.array([[0.1, np.nan], [0.0, 0.0]]), right[1]))
    with pytest.raises(ValueError, match="shape"):
        CameraFeatureStream(t, ids, xy, xy_right=(np.zeros((1, 2)), right[1]))
    with pytest.raises(ValueError, match="one xy_right"):
        CameraFeatureStream(t, ids, xy, xy_right=right[:1])


def test_simulated_stereo_matches_both_cameras_and_leaves_the_left_camera_unchanged() -> None:
    c, s = _short_scenario(5.0)
    cam = dataclasses.replace(c.camera, stereo_baseline_m=0.11)
    feats, lm = simulate_camera(s.truth, cam, 3)
    mono, _ = simulate_camera(s.truth, c.camera, 3)
    assert all(np.array_equal(a, b) for a, b in zip(feats.xy, mono.xy))  # own noise stream: left unchanged
    assert all(np.array_equal(a, b) for a, b in zip(feats.ids, mono.ids))
    right = cam.calibration_right()
    np.testing.assert_allclose(right.p_BC - cam.calibration().p_BC, right.R_BC @ np.array([0.11, 0.0, 0.0]))
    noiseless = dataclasses.replace(cam, pixel_std=0.0)
    f0, _ = simulate_camera(s.truth, noiseless, 3, landmarks=lm)
    k = 40
    R = quat_to_rotmat(s.truth.orientation[np.searchsorted(s.truth.t_ns, f0.t_ns[k])])
    p = s.truth.position[np.searchsorted(s.truth.t_ns, f0.t_ns[k])]
    # every finite right observation is the exact projection of some landmark into the right camera
    pc = (lm - (p + R @ right.p_BC)) @ (R @ right.R_BC)
    proj = pc[:, :2] / pc[:, 2:3]
    xr = f0.xy_right[k]
    ok = ~np.isnan(xr[:, 0])
    assert ok.mean() > 0.8
    allr = np.vstack(f0.xy_right)
    allr = allr[~np.isnan(allr[:, 0])]
    uv = cam.calibration().intrinsics.normalized_to_pixel(allr)
    assert np.all(cam.calibration().intrinsics.in_image(uv, cam.border_px - 1e-6))  # right views inside the image
    d = np.min(np.linalg.norm(xr[ok, None, :] - proj[None, pc[:, 2] > 0], axis=2), axis=1)
    assert d.max() < 1e-9


def test_stereo_feature_rows_use_both_cameras_and_stay_blind_to_heading() -> None:
    rng = np.random.default_rng(8)
    cam = dataclasses.replace(CameraSimConfig(), stereo_baseline_m=0.11, fx=460.0)
    left = cam.calibration()
    tilt = quat_to_rotmat(quat_exp(np.radians([0.0, 2.0, 0.5])))  # the right camera is not parallel (EuRoC: 0.8 deg)
    right = dataclasses.replace(cam.calibration_right(), intrinsics=dataclasses.replace(left.intrinsics, fx=470.0),
                                R_BC=cam.calibration_right().R_BC @ tilt)
    p_f = np.array([6.0, 0.5, 1.0])
    clones, obs = [], []
    for i in range(3):
        p, q = np.array([0.0, 0.3 * i, 0.05 * i]), quat_exp(rng.normal(0, 0.03, 3))
        clones.append(_Clone(i, p, q, p + rng.normal(0, 0.02, 3), quat_to_rotmat(quat_multiply(q, quat_exp(rng.normal(0, 0.02, 3))))))
        z = []
        for cal in (left, right):
            pc = cal.R_BC.T @ (quat_to_rotmat(q).T @ (p_f - p) - cal.p_BC)
            z.append(pc[:2] / pc[2])
        obs.append((i, z[0], z[1] if i != 1 else None))  # clone 1: no right match
    col = {c.cid: i for i, c in enumerate(clones)}
    P = np.eye(N_ERR + 18) * 1e-4
    g = _Gate()
    r_o, H_o = _feature_rows(obs, clones, col, P, (left, right), 1.0 / 460.0, MsckfConfig(), g, 0)
    assert g.dof == [2 * 5 - 3]  # 3 left + 2 right views
    assert np.abs(r_o).max() < 1e-9  # exact observations in both cameras
    N = np.zeros(P.shape[0])
    for i, c in enumerate(clones):
        N[N_ERR + 6 * i:N_ERR + 6 * i + 3] = -_skew(c.p_lin) @ GRAVITY_W
        N[N_ERR + 6 * i + 3:N_ERR + 6 * i + 6] = c.R_lin.T @ GRAVITY_W
    assert np.abs(H_o @ N).max() < 1e-12 * np.abs(H_o).max() * np.abs(N).max()
    # 1 px noise in each camera's own pixels: with right rows scaled to the left
    # camera's units, the feature statistic averages 1 per DOF even when the
    # focal lengths differ a lot
    rc = dataclasses.replace(right, intrinsics=dataclasses.replace(right.intrinsics, fx=300.0))
    Ptiny = np.eye(P.shape[0]) * 1e-12
    mc = MsckfConfig(gate_prob=1 - 1e-12)
    g2 = _Gate()
    for _ in range(400):
        noisy = [(i, z + rng.normal(0, 1 / 460.0, 2), None if zr is None else zr + rng.normal(0, 1 / 300.0, 2))
                 for i, z, zr in obs]
        _feature_rows(noisy, clones, col, Ptiny, (left, rc), 1.0 / 460.0, mc, g2, 0)
    assert 0.9 < np.sum(g2.d2) / np.sum(g2.dof) < 1.1
    # a single pose seen by both cameras can already be triangulated (baseline parallax)
    one = [(0, obs[0][1], obs[0][2])]
    assert _feature_rows(one, clones, col, P, (left, right), 1.0 / 460.0,
                         MsckfConfig(min_observations=3, min_parallax_deg=0.5), _Gate(), 0) is not None


def test_config_sections_reject_unknown_and_invalid_values() -> None:
    assert msckf_from_dict({"max_clones": 12}).max_clones == 12
    assert camera_sim_from_dict({"p_BC": [0, 0, 0.2]}).p_BC == (0.0, 0.0, 0.2)
    with pytest.raises(ConfigError, match="unknown"):
        msckf_from_dict({"max_clone": 12})
    with pytest.raises(ConfigError, match="integer"):
        msckf_from_dict({"max_clones": 10.5})
    with pytest.raises(ConfigError):
        msckf_from_dict({"gate_prob": 1.5})
    with pytest.raises(ConfigError):
        camera_sim_from_dict({"box_min": [0, 0]})
    assert msckf_from_dict({"observability_constrained": False}).observability_constrained is False
    with pytest.raises(ConfigError, match="true or false"):
        msckf_from_dict({"observability_constrained": 1})


# --------------------------------------------------------------------------- end to end

def test_input_checks() -> None:
    c, s = _short_scenario(2.0)
    feats, _ = simulate_camera(s.truth, c.camera, 1)
    with pytest.raises(ValueError, match="position fixes"):
        run_msckf(s.inputs, feats, c.camera.calibration(), c.imu_filter, c.msckf)
    off = CameraFeatureStream(feats.t_ns + 1, feats.ids, feats.xy)
    with pytest.raises(ValueError, match="IMU grid"):
        run_msckf(no_fixes(s.inputs), off, c.camera.calibration(), c.imu_filter, c.msckf)


@pytest.fixture(scope="module")
def flight():
    c, s = _short_scenario(40.0)
    feats, _ = simulate_camera(s.truth, c.camera, c.scenario.seed)
    inputs = no_fixes(s.inputs)
    h, st = run_msckf(inputs, feats, c.camera.calibration(), c.imu_filter, c.msckf)
    return c, s, inputs, feats, h, st


def test_camera_stops_imu_drift_and_stays_honest(flight) -> None:
    c, s, inputs, feats, h, st = flight
    e = position_errors3(s.truth, h)
    dr = position_errors3(s.truth, run_strapdown(inputs))
    assert dr[-1] > 100.0  # IMU alone (with biases) is far off after 40 s
    # what remains is mostly the unobservable initial heading error times the
    # distance from the start, and the filter knows it: error within 3 sigma
    assert e[-1] < 0.01 * dr[-1]
    assert e[-1] < 3.0 * np.sqrt(np.trace(h.P[-1, 0:3, 0:3]))
    # pixel noise model and covariance agree: NIS per DOF near 1 over thousands of features
    assert st.feature_d2.size > 2000
    assert 0.9 < st.pooled_nis_per_dof < 1.1
    # good tracks + honest filter: the 0.99 gate rejects about 1 % (binomial sd ~0.1 % here)
    assert 0.009 < 1.0 - st.feature_accepted.mean() < 0.014  # measured 1.11 % on this seed
    # NEES of the navigation states near its DOF on this seed (loose: one seed)
    assert 3.0 < nees3(s.truth, h, slice(0, 9)).mean() < 20.0
    assert np.sum(h.updated) > 0.9 * len(feats)


def test_wrong_extrinsic_corrupts_the_estimate_but_not_the_camera_nis(flight) -> None:
    """A 3-degree camera mounting error is absorbed into the attitude estimate:
    the tracks still look consistent (NIS per DOF stays near 1), while the
    estimate becomes wrong and badly overconfident. The filter cannot detect
    its own calibration error; the separate geometry check exists for this."""
    c, s, inputs, feats, h, st = flight
    calib = c.camera.calibration()
    bad = dataclasses.replace(calib, R_BC=calib.R_BC @ quat_to_rotmat(quat_exp(np.radians([3.0, 0.0, 0.0]))))
    hb, sb = run_msckf(inputs, feats, bad, c.imu_filter, c.msckf)
    e, eb = position_errors3(s.truth, h), position_errors3(s.truth, hb)
    assert eb[-1] > 3.0 * e[-1]
    assert nees3(s.truth, hb, slice(0, 9)).mean() > 100.0
    assert sb.pooled_nis_per_dof < 1.1


def test_perfect_sensors_track_the_truth_closely() -> None:
    """No IMU noise, no pixel noise, exact start: only the IMU biases (learned
    on the way) and discretization remain, so the error stays at centimetres."""
    c = load_msckf_sim_config(CFG)
    sc = dataclasses.replace(c.scenario, timing=dataclasses.replace(c.scenario.timing, duration_s=10.0),
                             imu=dataclasses.replace(c.scenario.imu, accel_noise_std=0.0, gyro_noise_std=0.0))
    s = build_scenario3d(sc)
    tr = s.truth
    exact = dataclasses.replace(s.inputs.initial, position=tr.position[0].copy(), velocity=tr.velocity[0].copy(),
                                orientation=tr.orientation[0].copy(), position_std=1e-3, velocity_std=1e-3,
                                attitude_std=1e-4)
    inputs = dataclasses.replace(no_fixes(s.inputs), initial=exact)
    cam = dataclasses.replace(c.camera, pixel_std=0.0)
    feats, _ = simulate_camera(tr, cam, 3)
    mc = dataclasses.replace(c.msckf, pixel_std=0.05)
    h, st = run_msckf(inputs, feats, cam.calibration(), c.imu_filter, mc)
    e = position_errors3(tr, h)
    dr = position_errors3(tr, run_strapdown(inputs))
    assert dr[-1] > 1.0  # the biases alone move the IMU-only solution by metres
    assert e.max() < 0.05
    assert math.isfinite(st.pooled_nis_per_dof)


# --------------------------------------------------------------------------- standing still

def _hover_scenario(duration_s: float):
    """Vehicle at rest (no motion, no rotation) with IMU biases and noise."""
    from aerotrace.config3d import AngleProfile

    c = load_msckf_sim_config(CFG)
    traj = dataclasses.replace(c.scenario.trajectory, v0=(0.0, 0.0, 0.0), a0=(0.0, 0.0, 0.0), components=(),
                               roll=AngleProfile(), pitch=AngleProfile(), yaw=AngleProfile(offset_rad=0.3))
    sc = dataclasses.replace(c.scenario, trajectory=traj,
                             timing=dataclasses.replace(c.scenario.timing, duration_s=duration_s))
    return c, build_scenario3d(sc)


def test_rest_detection_stops_drift_when_nothing_moves() -> None:
    """At rest there is no parallax, so the camera alone gives no updates and
    the IMU drifts; the image-based zero-velocity update holds the vehicle."""
    c, s = _hover_scenario(20.0)
    feats, _ = simulate_camera(s.truth, c.camera, 4)
    inputs = no_fixes(s.inputs)
    calib = c.camera.calibration()
    h_off, st_off = run_msckf(inputs, feats, calib, c.imu_filter, c.msckf)
    h_on, st_on = run_msckf(inputs, feats, calib, c.imu_filter,
                            dataclasses.replace(c.msckf, zupt_max_disparity_px=3.0, zupt_min_frames=3))
    with pytest.raises(ValueError, match="stereo needs"):
        run_msckf(inputs, feats, calib, c.imu_filter, c.msckf, calib_right=calib)
    assert st_off.feature_accepted.size == 0 or st_off.accepted_per_frame.sum() == 0  # no parallax, no updates
    assert not st_off.zupt.any()
    assert st_on.zupt[3:].all() and not st_on.zupt[:3].any()  # from the third still frame on
    e_off, e_on = position_errors3(s.truth, h_off), position_errors3(s.truth, h_on)
    e0 = e_on[0]
    assert e_off[-1] > 5.0  # IMU drift with biases, 20 s
    assert e_on[-1] < e0 + 0.05
    assert np.linalg.norm(h_on.velocity[-1]) < 0.01


def test_stereo_sees_depth_at_rest_and_stops_drift_without_rest_detection() -> None:
    """Two cameras triangulate from their baseline alone, so even with no motion
    (and rest detection off) the camera holds the IMU; one camera cannot."""
    c, s = _hover_scenario(20.0)
    cam = dataclasses.replace(c.camera, stereo_baseline_m=0.11, clearance_m=1.0)  # some points within a few m
    feats, _ = simulate_camera(s.truth, cam, 4)
    inputs = no_fixes(s.inputs)
    mc = dataclasses.replace(c.msckf, min_parallax_deg=0.5)  # 0.11 m baseline: 0.5 deg up to 12.6 m depth
    h_st, st = run_msckf(inputs, feats, cam.calibration(), c.imu_filter, mc, calib_right=cam.calibration_right())
    h_mono, _ = run_msckf(inputs, dataclasses.replace(feats, xy_right=None), cam.calibration(), c.imu_filter, mc)
    e_st, e_mono = position_errors3(s.truth, h_st), position_errors3(s.truth, h_mono)
    assert not st.zupt.any()
    assert e_mono[-1] > 5.0
    assert e_st[-1] < e_st[0] + 0.1
    assert np.linalg.norm(h_st.velocity[-1]) < 0.03
    assert 0.8 < st.pooled_nis_per_dof < 1.3


def test_rest_detection_does_not_fire_while_moving(flight) -> None:
    c, s, inputs, feats, h, st = flight
    _, st_on = run_msckf(inputs, feats, c.camera.calibration(), c.imu_filter,
                         dataclasses.replace(c.msckf, zupt_max_disparity_px=0.3))
    assert not st_on.zupt.any()


def test_euroc_msckf_config_modes(tmp_path) -> None:
    from aerotrace.config_vision import load_msckf_euroc_config

    c = load_msckf_euroc_config(REPO / "configs" / "msckf_euroc.yaml")
    assert c.modes == ("mono", "stereo", "stereo_no_rest") and c.max_epipolar_px == 1.0
    base = (f"runs: [{REPO / 'configs' / 'euroc_mh01.yaml'}]\nimu_noise_scale: 8\n"
            "initial_position_std: 0.05\nwindows: [10]\n")
    f = tmp_path / "m.yaml"
    f.write_text(base)
    assert load_msckf_euroc_config(f).modes == ("mono",)
    for bad in ("[mono, mono]", "[lidar]", "[]"):
        f.write_text(base + f"modes: {bad}\n")
        with pytest.raises(ConfigError, match="modes"):
            load_msckf_euroc_config(f)


def test_euroc_msckf_config_loads_and_rejects_max_clones(tmp_path) -> None:
    from aerotrace.config_vision import load_msckf_euroc_config

    c = load_msckf_euroc_config(REPO / "configs" / "msckf_euroc.yaml")
    assert c.windows == (10, 20) and c.imu_noise_scale == 8.0
    assert [r[0].name for r in c.runs] == ["euroc_mh01.yaml", "euroc_v101.yaml"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"runs: [{REPO / 'configs' / 'euroc_mh01.yaml'}]\nimu_noise_scale: 8\n"
                   "initial_position_std: 0.05\nwindows: [10]\nmsckf: {max_clones: 12}\n")
    with pytest.raises(ConfigError, match="max_clones"):
        load_msckf_euroc_config(bad)
    bad.write_text(f"runs: [{REPO / 'configs' / 'euroc_mh01.yaml'}]\nimu_noise_scale: 8\n"
                   "initial_position_std: 0.05\nwindows: [2]\n")
    with pytest.raises(ConfigError, match="windows"):
        load_msckf_euroc_config(bad)


EUROC_MH01 = REPO / "data" / "raw" / "euroc" / "MH_01_easy.zip"


@pytest.mark.skipif(not EUROC_MH01.exists(), reason="EuRoC MH_01 not downloaded")
def test_real_euroc_first_seconds_of_flight() -> None:
    """Real IMU + real images over the first 30 s of MH_01 (rest, then take-off):
    rest is detected from the images, and the filter stays within decimetres;
    stereo does the same with rest detection switched off."""
    pytest.importorskip("cv2")
    from aerotrace.config_vision import load_msckf_euroc_config
    from aerotrace.datasets.euroc import load_euroc, load_euroc_camera
    from aerotrace.datasets.euroc_features import track_euroc
    from aerotrace.datasets.euroc_scenario import build_euroc_scenario
    from aerotrace.experiments.run_euroc import scaled

    c = load_msckf_euroc_config(REPO / "configs" / "msckf_euroc.yaml")
    _, run_cfg, fc = c.runs[0]
    seq = load_euroc(run_cfg.path)
    end_s = run_cfg.align_start_s + run_cfg.align_s + 30.0
    s = build_euroc_scenario(seq, dataclasses.replace(run_cfg, end_s=end_s, position_std=c.initial_position_std))
    cam = load_euroc_camera(run_cfg.path, "cam0")
    cam_r = load_euroc_camera(run_cfg.path, "cam1")
    stereo = track_euroc(cam, s.t0_ns, s.t0_ns + int(s.inputs.imu.t_ns[-1]), cam_right=cam_r)
    feats = dataclasses.replace(stereo, xy_right=None)
    h, st = run_msckf(no_fixes(s.inputs), feats, cam.calibration, scaled(fc, c.imu_noise_scale),
                      dataclasses.replace(c.msckf, max_clones=10))
    e = position_errors3(s.reference, h)
    rest = s.reference.velocity[np.searchsorted(s.reference.t_ns, feats.t_ns)]
    assert st.zupt.sum() > 100
    assert np.all(np.linalg.norm(rest[st.zupt], axis=1) < 0.03)  # only fired while the reference is at rest
    assert e.max() < 0.5
    assert 0.5 < st.pooled_nis_per_dof < 2.0
    # stereo, with rest detection off: the baseline alone holds the drone at rest
    assert np.mean([np.mean(~np.isnan(x[:, 0])) for x in stereo.xy_right]) > 0.6
    from aerotrace.vision.camera import essential, relative_pose, sampson_distance
    cl, cr = cam.calibration, cam_r.calibration
    E = essential(*relative_pose(cl.R_BC, cl.p_BC, cr.R_BC, cr.p_BC))
    xl, xr = np.vstack(stereo.xy), np.vstack(stereo.xy_right)
    m = ~np.isnan(xr[:, 0])
    one = np.ones((int(m.sum()), 1))
    assert np.all(sampson_distance(E, np.hstack([xl[m], one]), np.hstack([xr[m], one])) * cl.intrinsics.fx < 1.0)
    h2, st2 = run_msckf(no_fixes(s.inputs), stereo, cam.calibration, scaled(fc, c.imu_noise_scale),
                        dataclasses.replace(c.msckf, max_clones=10, zupt_max_disparity_px=0.0),
                        calib_right=cam_r.calibration)
    assert not st2.zupt.any()
    assert position_errors3(s.reference, h2).max() < 0.5
    assert 0.4 < st2.pooled_nis_per_dof < 2.5
