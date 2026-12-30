"""Camera model, EuRoC camera loading, epipolar checks and the KLT front end.

The camera model and the epipolar geometry are tested against exact
synthetic scenes (known 3D points, known poses). The tracker tests need
OpenCV (the optional ``vision`` extra) and are skipped without it; so is
the check on the real EuRoC images.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aerotrace.datasets.euroc import EurocFormatError, RawReference, load_euroc_camera
from aerotrace.evaluation.camera_geometry import (
    build_pairs,
    camera_poses,
    fit_body_offset,
    pair_errors_px,
    stereo_errors_px,
)
from aerotrace.geometry import quat_exp, quat_from_euler, quat_multiply, quat_to_rotmat
from aerotrace.vision.camera import CameraCalibration, PinholeRadTan, essential, relative_pose, sampson_distance

REPO = Path(__file__).resolve().parents[2]
MH01 = REPO / "data" / "raw" / "euroc" / "MH_01_easy.zip"

# EuRoC cam0 / cam1 values (strong barrel distortion).
CAM0 = PinholeRadTan(458.654, 457.296, 367.215, 248.375, -0.28340811, 0.07395907, 0.00019359, 1.76187114e-05, 752, 480)
CAM1 = PinholeRadTan(457.587, 456.134, 379.999, 255.238, -0.28368365, 0.07451284, -0.00010473, -3.5559e-05, 752, 480)
R_BC0 = np.array([[0.0148655429818, -0.999880929698, 0.00414029679422],
                  [0.999557249008, 0.0149672133247, 0.025715529948],
                  [-0.0257744366974, 0.00375618835797, 0.999660727178]])
U, _, Vt = np.linalg.svd(R_BC0)
R_BC0 = U @ Vt
P_BC0 = np.array([-0.0216401454975, -0.064676986768, 0.00981073058949])
CALIB0 = CameraCalibration("cam0", CAM0, R_BC0, P_BC0, 20.0)
CALIB1 = CameraCalibration("cam1", CAM1, R_BC0, P_BC0 + R_BC0 @ np.array([0.11, 0.0, 0.0]), 20.0)


# ---------------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------------

def _points_in_view(rng: np.random.Generator, n: int) -> np.ndarray:
    xy = rng.uniform(-1, 1, (n, 2)) * np.array([0.8, 0.5])
    return np.c_[xy, np.ones(n)] * rng.uniform(0.5, 20.0, (n, 1))


def test_project_and_undistort_round_trip() -> None:
    rng = np.random.default_rng(0)
    p = _points_in_view(rng, 2000)
    uv = CAM0.project(p)
    assert np.all(CAM0.in_image(uv))
    np.testing.assert_allclose(CAM0.pixel_to_normalized(uv), p[:, :2] / p[:, 2:], atol=1e-12)
    f = CAM0.bearing(uv)
    np.testing.assert_allclose(f[:, 2], 1.0)
    # Behind the camera -> NaN, never a mirrored pixel.
    assert np.all(np.isnan(CAM0.project(np.array([[0.1, 0.2, -1.0], [0.0, 0.0, 0.0]]))))


def test_distortion_formula_and_jacobian() -> None:
    c = PinholeRadTan(400.0, 400.0, 320.0, 240.0, -0.3, 0.1, 0.001, -0.002, 640, 480)
    x, y = 0.3, -0.2
    r2 = x * x + y * y
    rad = 1 - 0.3 * r2 + 0.1 * r2 * r2
    expect = [x * rad + 2 * 0.001 * x * y + -0.002 * (r2 + 2 * x * x),
              y * rad + 0.001 * (r2 + 2 * y * y) + 2 * -0.002 * x * y]
    np.testing.assert_allclose(c.distort(np.array([[x, y]]))[0], expect, rtol=1e-14)
    pts = np.random.default_rng(1).uniform(-0.8, 0.8, (50, 2))
    J = c._distort_jacobian(pts)
    h = 1e-7
    for k in range(2):
        e = np.zeros(2)
        e[k] = h
        num = (c.distort(pts + e) - c.distort(pts - e)) / (2 * h)
        np.testing.assert_allclose(J[:, :, k], num, atol=1e-7)


def test_undistort_flags_points_beyond_a_fold() -> None:
    # k1 = -0.5: r_d = r - 0.5 r^3 peaks at r_d = 0.544 (r = 0.816). r_d = 0.7
    # has no valid inverse, only a mirrored one on the far side of the fold.
    c = PinholeRadTan(400.0, 400.0, 320.0, 240.0, -0.5, 0.0, 0.0, 0.0, 640, 480)
    out = c.undistort(np.array([[0.7, 0.0], [0.3, 0.1]]))
    assert np.all(np.isnan(out[0])) and np.all(np.isfinite(out[1]))
    # EuRoC's lens has no fold: distortion keeps increasing with radius, so
    # even points far outside the image invert validly.
    far = CAM0.undistort(np.array([[5.0, 5.0]]))
    np.testing.assert_allclose(CAM0.distort(far), [[5.0, 5.0]], atol=1e-10)


def test_matches_opencv_projection() -> None:
    cv2 = pytest.importorskip("cv2")
    p = _points_in_view(np.random.default_rng(2), 500)
    uv_cv, _ = cv2.projectPoints(p, np.zeros(3), np.zeros(3), CAM0.K, np.array([CAM0.k1, CAM0.k2, CAM0.p1, CAM0.p2]))
    np.testing.assert_allclose(CAM0.project(p), uv_cv[:, 0], atol=1e-9)


def test_sampson_distance_known_value() -> None:
    # Pure sideways translation: the constraint is y1 = y2, and the Sampson
    # distance is |y1 - y2| / sqrt(2) (each point moves half the gap).
    E = essential(np.eye(3), np.array([1.0, 0.0, 0.0]))
    f1 = np.array([[0.1, 0.20, 1.0], [-0.3, 0.05, 1.0]])
    f2 = np.array([[0.4, 0.23, 1.0], [-0.1, 0.05, 1.0]])
    np.testing.assert_allclose(sampson_distance(E, f1, f2), [0.03 / np.sqrt(2), 0.0], atol=1e-15)


# ---------------------------------------------------------------------------
# Synthetic scene: reference poses, landmarks, exact pixel tracks
# ---------------------------------------------------------------------------

def _scene(n_frames: int = 60, seed: int = 3):
    """A body flying a curved path past a wall of landmarks, at 20 Hz."""
    rng = np.random.default_rng(seed)
    t_img = 1_000_000_000 + np.arange(n_frames, dtype=np.int64) * 50_000_000
    t_ref = np.arange(t_img[0] - 100_000_000, t_img[-1] + 100_000_000, 5_000_000, dtype=np.int64)
    s = (t_ref - t_ref[0]) / 1e9
    pos = np.c_[1.5 * np.sin(0.6 * s), 0.8 * s, 1.0 + 0.2 * np.sin(1.1 * s)]
    # Body x up-ish like the EuRoC IMU; camera (z forward) then looks along world +x.
    q = quat_multiply(quat_from_euler(0.05 * np.sin(s), -1.2 + 0.1 * np.sin(0.7 * s), 0.2 * np.sin(0.5 * s)),
                      np.tile(quat_from_euler(0.0, 0.0, 0.0), (s.size, 1)))
    zeros = np.zeros_like(pos)
    ref = RawReference(t_ns=t_ref, position=pos, orientation=q, velocity=zeros, gyro_bias=zeros, accel_bias=zeros)
    R_WC, p_WC = camera_poses(ref, CALIB0, t_img)
    centre = p_WC.mean(axis=0) + 6.0 * R_WC[n_frames // 2][:, 2]
    land = centre + rng.uniform(-6, 6, (3000, 3))
    ids, rays = [], []
    for k in range(n_frames):
        pc = (land - p_WC[k]) @ R_WC[k]
        uv = CAM0.project(pc)
        vis = np.where((pc[:, 2] > 0.5) & CAM0.in_image(uv, margin=5))[0]
        ids.append(vis.astype(np.int64))
        rays.append(CAM0.bearing(uv[vis]))
    return ref, t_img, ids, rays, land, R_WC, p_WC


def test_epipolar_errors_vanish_for_exact_tracks_and_grow_with_errors() -> None:
    ref, t_img, ids, rays, *_ = _scene()
    pairs = build_pairs(ids, rays, gap=5)
    assert pairs.frame_a.size > 40 and pairs.f_a.shape[0] > 1000
    R, p = camera_poses(ref, CALIB0, t_img)
    e = pair_errors_px(pairs, R, p, CAM0.fx)
    assert np.max(e) < 1e-6
    # A 20 ms clock error and a wrong extrinsic each show up clearly.
    R2, p2 = camera_poses(ref, CALIB0, t_img, shift_ns=20_000_000)
    assert np.median(pair_errors_px(pairs, R2, p2, CAM0.fx)) > 0.05
    wrong = CameraCalibration("cam0", CAM0, np.eye(3), P_BC0, 20.0)
    R3, p3 = camera_poses(ref, wrong, t_img)
    assert np.median(pair_errors_px(pairs, R3, p3, CAM0.fx)) > 5.0


def test_pairs_without_translation_are_skipped() -> None:
    # Hovering (rotation only): E = [0]x R = 0 and the distance is 0/0.
    # Such pairs must be dropped, not returned as NaN or as zero error.
    _, _, ids, rays, _, R_WC, p_WC = _scene()
    pairs = build_pairs(ids, rays, gap=5)
    still = np.repeat(p_WC[:1], p_WC.shape[0], axis=0)
    assert pair_errors_px(pairs, R_WC, still, CAM0.fx).size == 0
    p_part = p_WC.copy()
    p_part[:30] = p_WC[0]  # first half hovering, second half moving
    e = pair_errors_px(pairs, R_WC, p_part, CAM0.fx)
    assert 0 < e.size < pairs.f_a.shape[0] and np.all(np.isfinite(e))


def test_fit_body_offset_recovers_a_planted_reference_error() -> None:
    ref, t_img, ids, rays, *_ = _scene()
    pairs = build_pairs(ids, rays, gap=5, stride=2)
    delta = np.radians([1.5, -0.8, 2.0])
    # Reference attitude corrupted as q_ref = q_true ⊗ Exp(-δ).
    bad = RawReference(ref.t_ns, ref.position, quat_multiply(ref.orientation, np.tile(quat_exp(-delta), (ref.t_ns.size, 1))),
                       ref.velocity, ref.gyro_bias, ref.accel_bias)
    est, cost = fit_body_offset(pairs, bad, CALIB0, t_img)
    np.testing.assert_allclose(np.degrees(est), np.degrees(delta), atol=0.03)
    assert cost < 0.01
    est0, _ = fit_body_offset(pairs, ref, CALIB0, t_img)
    assert np.degrees(np.linalg.norm(est0)) < 0.03


def test_stereo_errors_from_extrinsics() -> None:
    rng = np.random.default_rng(4)
    p_b = R_BC0 @ _points_in_view(rng, 300).T
    p_b = p_b.T + P_BC0
    f = []
    for c in (CALIB0, CALIB1):
        pc = (p_b - c.p_BC) @ c.R_BC
        f.append(c.intrinsics.bearing(c.intrinsics.project(pc)))
    assert np.max(stereo_errors_px(CALIB0, CALIB1, f[0], f[1])) < 1e-6
    shifted = f[1] + np.array([0.0, 2.0 / CAM1.fy, 0.0])  # 2 px vertical: across the epipolar lines
    assert np.median(stereo_errors_px(CALIB0, CALIB1, f[0], shifted)) == pytest.approx(np.sqrt(2.0), rel=0.1)


def test_relative_pose_convention() -> None:
    R1 = quat_to_rotmat(quat_from_euler(0.1, 0.2, 0.3))
    R2 = quat_to_rotmat(quat_from_euler(-0.2, 0.1, 0.5))
    p1, p2 = np.array([1.0, 2.0, 3.0]), np.array([0.5, 2.5, 2.0])
    X_w = np.array([4.0, -1.0, 7.0])
    R21, t21 = relative_pose(R1, p1, R2, p2)
    np.testing.assert_allclose(R21 @ (R1.T @ (X_w - p1)) + t21, R2.T @ (X_w - p2), atol=1e-12)
    # The essential matrix built from it satisfies f2^T E f1 = 0 for a
    # general rotation (E = [t]x R, not R [t]x).
    rng = np.random.default_rng(8)
    X = rng.uniform(-3, 3, (20, 3)) + np.array([3.0, 3.0, 10.0])
    x1, x2 = (X - p1) @ R1, (X - p2) @ R2
    f1, f2 = x1 / x1[:, 2:], x2 / x2[:, 2:]
    np.testing.assert_allclose(np.einsum("ni,ij,nj->n", f2, essential(R21, t21), f1), 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# EuRoC camera loader
# ---------------------------------------------------------------------------

CAM_YAML = """sensor_type: camera
T_BS:
  cols: 4
  rows: 4
  data: [{r}, -0.0216401454975, {r2}, -0.064676986768, {r3}, 0.00981073058949, 0.0, 0.0, 0.0, 1.0]
rate_hz: 20
resolution: [752, 480]
camera_model: {model}
intrinsics: [458.654, 457.296, 367.215, 248.375]
distortion_model: radial-tangential
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
"""


def _write_cam(root: Path, model: str = "pinhole", R: np.ndarray = R_BC0) -> Path:
    d = root / "mav0" / "cam0"
    (d / "data").mkdir(parents=True)
    rows = [", ".join(f"{x:.12g}" for x in R[i]) for i in range(3)]
    (d / "sensor.yaml").write_text(CAM_YAML.format(r=rows[0], r2=rows[1], r3=rows[2], model=model))
    t = 1_403_636_579_763_555_584 + np.arange(3, dtype=np.int64) * 50_000_000
    (d / "data.csv").write_text("#timestamp [ns],filename\n" + "".join(f"{x},{x}.png\n" for x in t))
    for k, x in enumerate(t):
        (d / "data" / f"{x}.png").write_bytes(bytes([k]) * 10)
    return root


def test_camera_loader(tmp_path: Path) -> None:
    cam = load_euroc_camera(_write_cam(tmp_path / "ok"), "cam0")
    assert len(cam) == 3 and cam.t_ns.dtype == np.int64
    c = cam.calibration
    assert c.intrinsics.fx == 458.654 and c.intrinsics.width == 752 and c.rate_hz == 20.0
    np.testing.assert_allclose(c.R_BC.T @ c.R_BC, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(c.R_BC, R_BC0, atol=1e-10)
    np.testing.assert_allclose(c.p_BC, P_BC0)
    assert cam.read_png(2) == bytes([2]) * 10
    with pytest.raises(EurocFormatError):
        load_euroc_camera(_write_cam(tmp_path / "fisheye", model="omni"), "cam0")
    with pytest.raises(EurocFormatError):  # scaled rotation is not rigid
        load_euroc_camera(_write_cam(tmp_path / "scaled", R=1.1 * R_BC0), "cam0")
    with pytest.raises(ValueError):
        load_euroc_camera(tmp_path / "ok", "cam2")


# ---------------------------------------------------------------------------
# KLT front end (OpenCV)
# ---------------------------------------------------------------------------

def _texture(rng: np.random.Generator, h: int = 480, w: int = 752) -> np.ndarray:
    cv2 = pytest.importorskip("cv2")
    img = rng.uniform(0, 255, (h // 8, w // 8)).astype(np.float32)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 2.0), 0, 255).astype(np.uint8)


def test_klt_tracks_a_known_shift_with_persistent_ids() -> None:
    cv2 = pytest.importorskip("cv2")
    from aerotrace.vision.tracking import KltTracker, TrackerParams

    rng = np.random.default_rng(5)
    img = _texture(rng)
    shift = np.array([3.25, -1.5])
    moved = cv2.warpAffine(img, np.array([[1, 0, shift[0]], [0, 1, shift[1]]], dtype=np.float64),
                           (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    tr = KltTracker(TrackerParams(max_features=100))
    a = tr.track(img)
    assert 80 <= a.ids.size <= 100 and np.unique(a.ids).size == a.ids.size
    b = tr.track(moved)
    common, ia, ib = np.intersect1d(a.ids, b.ids, return_indices=True)
    assert common.size > 0.8 * a.ids.size
    d = b.uv[ib] - a.uv[ia]
    np.testing.assert_allclose(np.median(d, axis=0), shift, atol=0.05)
    # Ids are never reused; new detections top the count back up.
    assert b.ids.size <= 100 and np.unique(b.ids).size == b.ids.size
    assert set(b.ids) - set(a.ids) == set(range(a.ids.size, a.ids.size + len(set(b.ids) - set(a.ids))))


def test_klt_drops_tracks_that_vanish() -> None:
    pytest.importorskip("cv2")
    from aerotrace.vision.tracking import KltTracker, TrackerParams

    rng = np.random.default_rng(6)
    tr = KltTracker(TrackerParams(max_features=80))
    a = tr.track(_texture(rng))
    b = tr.track(_texture(rng))  # an unrelated image: nothing should survive the forward-backward check
    assert np.intersect1d(a.ids, b.ids).size < 0.1 * a.ids.size


def test_stereo_match_known_disparity() -> None:
    cv2 = pytest.importorskip("cv2")
    from aerotrace.vision.tracking import KltTracker, match_stereo

    img = _texture(np.random.default_rng(7))
    right = cv2.warpAffine(img, np.array([[1, 0, -12.5], [0, 1, 0]], dtype=np.float64), (img.shape[1], img.shape[0]),
                           flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    f = KltTracker().track(img)
    uv, ok = match_stereo(img, right, f.uv)
    assert ok.mean() > 0.8
    np.testing.assert_allclose(np.median(uv[ok] - f.uv[ok], axis=0), [-12.5, 0.0], atol=0.05)


# ---------------------------------------------------------------------------
# Real EuRoC images (skipped without the data and OpenCV)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not MH01.is_file(), reason="EuRoC MH_01_easy not downloaded (see data/README.md)")
def test_real_mh01_camera_geometry() -> None:
    pytest.importorskip("cv2")
    from aerotrace.experiments.camera_check import check_sequence
    from aerotrace.vision.tracking import TrackerParams

    res, _ = check_sequence(MH01, gap=5, stride=2, stereo_every=10, max_frames=400, params=TrackerParams())
    assert res["stereo"]["median_px"] < 0.3
    assert res["temporal"]["median_px"] < 0.5
    assert abs(res["best_time_shift_ms"]) < 3.0
    assert res["control_extrinsic_rotation_identity"]["median_px"] > 5.0
