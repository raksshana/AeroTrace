"""Synthetic camera: static landmarks seen by a camera on the simulated vehicle.

Measurement model (the noise assumptions of the camera experiments)::

    camera pose:  R_WC = R_WB R_BC,  p_WC = p_WB + R_WB p_BC      (from the truth)
    point:        p_C = R_WC^T (p_i - p_WC)
    pixel:        uv = project(p_C) + n,   n ~ N(0, pixel_std^2 I)   (white, per axis, per frame)

A landmark is observed when its depth lies in ``[min_range_m, max_range_m]``
and the noisy pixel is inside the image (``border_px`` margin). Tracks
behave like a tracker's: a landmark gets a new track id each time it comes
into view, and an existing track is lost with probability
``track_loss_prob`` per frame (the landmark is then re-detected at once
under a new id, as a tracker re-detecting a corner would). Observations are converted to
undistorted normalized coordinates with ``intrinsics.pixel_to_normalized``,
the same path real tracks take.

Landmarks are uniform in a box, excluding a tube of radius ``clearance_m``
around the flight path (nothing to fly into). Data association is perfect
(no wrong matches); that is an idealization.

Random streams (from ``scenario3d.make_rngs3d``): ``landmarks``,
``pixel_noise``, ``track_loss``, each used only here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerotrace.geometry import quat_to_rotmat
from aerotrace.simulation.scenario3d import make_rngs3d
from aerotrace.types import FloatArray
from aerotrace.types3d import CameraFeatureStream, GroundTruth3D
from aerotrace.vision.camera import CameraCalibration, PinholeRadTan

#: Forward-looking camera on a FLU body: optical axis (camera z) = body x,
#: image right (camera x) = body -y, image down (camera y) = body -z.
R_BC_FORWARD: FloatArray = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
R_BC_FORWARD.setflags(write=False)


@dataclass(frozen=True)
class CameraSimConfig:
    """Synthetic camera and landmark field.

    Attributes:
        rate_hz: frame rate; must divide the IMU rate (frames on the IMU grid).
        pixel_std: pixel noise std per axis (px).
        fx, fy, cx, cy, width, height: pinhole intrinsics (no distortion).
        p_BC: camera centre in the body frame (m). Orientation: ``R_BC_FORWARD``.
        n_landmarks: number of points in the box.
        box_min, box_max: landmark box corners in W (m).
        clearance_m: no landmark within this distance of the flight path.
        min_range_m, max_range_m: depth range at which points are observed.
        border_px: image margin.
        track_loss_prob: per-frame probability that a track is lost.
        stereo_baseline_m: 0 for one camera; otherwise a second, identical
            camera with the same orientation, this far along the first
            camera's +x axis (to its right), like a rectified stereo rig.
            Features are tracked in the left camera; the right camera
            reports them where it sees them (independent pixel noise).
    """

    rate_hz: float = 20.0
    pixel_std: float = 1.0
    fx: float = 458.0
    fy: float = 457.0
    cx: float = 367.0
    cy: float = 248.0
    width: int = 752
    height: int = 480
    p_BC: tuple[float, float, float] = (0.1, 0.0, 0.0)
    n_landmarks: int = 3000
    box_min: tuple[float, float, float] = (-100.0, -70.0, -5.0)
    box_max: tuple[float, float, float] = (100.0, 70.0, 35.0)
    clearance_m: float = 5.0
    min_range_m: float = 1.0
    max_range_m: float = 60.0
    border_px: float = 8.0
    track_loss_prob: float = 0.02
    stereo_baseline_m: float = 0.0

    def __post_init__(self) -> None:
        if not (self.rate_hz > 0 and self.pixel_std >= 0 and self.n_landmarks >= 1 and self.clearance_m >= 0):
            raise ValueError("need rate_hz > 0, pixel_std >= 0, n_landmarks >= 1, clearance_m >= 0")
        if not 0.0 < self.min_range_m < self.max_range_m or not 0.0 <= self.track_loss_prob < 1.0:
            raise ValueError("need 0 < min_range_m < max_range_m and 0 <= track_loss_prob < 1")
        if not self.stereo_baseline_m >= 0.0:
            raise ValueError("stereo_baseline_m must be >= 0")
        if any(lo >= hi for lo, hi in zip(self.box_min, self.box_max)):
            raise ValueError("box_min must be below box_max on every axis")

    def calibration(self) -> CameraCalibration:
        intr = PinholeRadTan(self.fx, self.fy, self.cx, self.cy, 0.0, 0.0, 0.0, 0.0, self.width, self.height)
        return CameraCalibration("sim_cam", intr, R_BC_FORWARD.copy(), np.array(self.p_BC, dtype=np.float64),
                                 self.rate_hz)

    def calibration_right(self) -> CameraCalibration | None:
        """The second camera of a stereo rig, or None for a single camera."""
        if self.stereo_baseline_m == 0.0:
            return None
        left = self.calibration()
        p = left.p_BC + left.R_BC @ np.array([self.stereo_baseline_m, 0.0, 0.0])
        return CameraCalibration("sim_cam_right", left.intrinsics, left.R_BC.copy(), p, self.rate_hz)


def place_landmarks(truth: GroundTruth3D, cfg: CameraSimConfig, rng: np.random.Generator) -> FloatArray:
    """(L, 3) landmarks uniform in the box, at least ``clearance_m`` from the path."""
    lo, hi = np.array(cfg.box_min), np.array(cfg.box_max)
    path = truth.position[:: max(1, truth.t_ns.size // 2000)]
    pts = np.empty((0, 3))
    while pts.shape[0] < cfg.n_landmarks:
        cand = rng.uniform(lo, hi, size=(2 * cfg.n_landmarks, 3))
        d2 = np.min(((cand[:, None, :] - path[None, :, :]) ** 2).sum(axis=2), axis=1)
        pts = np.vstack([pts, cand[d2 >= cfg.clearance_m**2]])
    return pts[:cfg.n_landmarks]


def simulate_camera(truth: GroundTruth3D, cfg: CameraSimConfig, seed: int,
                    landmarks: FloatArray | None = None) -> tuple[CameraFeatureStream, FloatArray]:
    """Feature tracks of the landmark field along the true flight.

    Returns the stream (for the estimator) and the landmarks (evaluation only).
    """
    rngs = make_rngs3d(seed)
    calib = cfg.calibration()
    intr = calib.intrinsics
    if landmarks is None:
        landmarks = place_landmarks(truth, cfg, rngs["landmarks"])
    dt_imu = np.diff(truth.t_ns)
    step_ns = 1e9 / cfg.rate_hz
    dec = step_ns / dt_imu[0]
    if np.any(dt_imu != dt_imu[0]) or abs(dec - round(dec)) > 1e-9:
        raise ValueError("camera rate must divide a uniform IMU rate")
    frames = np.arange(0, truth.t_ns.size, int(round(dec)))
    R_WB = quat_to_rotmat(truth.orientation[frames])
    right = cfg.calibration_right()
    track = np.full(landmarks.shape[0], -1, dtype=np.int64)
    next_id = 0
    ids_out, xy_out, xyr_out = [], [], []
    for j, k in enumerate(frames):
        R_WC = R_WB[j] @ calib.R_BC
        p_WC = truth.position[k] + R_WB[j] @ calib.p_BC
        pc = (landmarks - p_WC) @ R_WC  # rows: R_WC^T (p - p_WC)
        z = pc[:, 2]
        front = (z >= cfg.min_range_m) & (z <= cfg.max_range_m)
        uv = np.full((landmarks.shape[0], 2), np.nan)
        uv[front] = intr.project(pc[front]) + rngs["pixel_noise"].normal(0.0, cfg.pixel_std, (int(front.sum()), 2))
        vis = front & intr.in_image(uv, cfg.border_px)
        lost = rngs["track_loss"].uniform(size=landmarks.shape[0]) < cfg.track_loss_prob
        track[~vis | (lost & (track >= 0))] = -1
        new = vis & (track < 0)
        track[new] = np.arange(next_id, next_id + int(new.sum()))
        next_id += int(new.sum())
        ids_out.append(track[vis].copy())
        xy_out.append(intr.pixel_to_normalized(uv[vis]))
        if right is not None:
            p_WR = truth.position[k] + R_WB[j] @ right.p_BC
            pr = (landmarks[vis] - p_WR) @ R_WC
            noise = rngs["pixel_noise_right"].normal(0.0, cfg.pixel_std, (pr.shape[0], 2))
            uvr = np.full((pr.shape[0], 2), np.nan)
            ok = pr[:, 2] >= cfg.min_range_m
            uvr[ok] = intr.project(pr[ok]) + noise[ok]
            ok &= intr.in_image(uvr, cfg.border_px)
            xyr = np.full((pr.shape[0], 2), np.nan)
            xyr[ok] = intr.pixel_to_normalized(uvr[ok])
            xyr_out.append(xyr)
    stream = CameraFeatureStream(t_ns=truth.t_ns[frames].copy(), ids=tuple(ids_out), xy=tuple(xy_out),
                                 xy_right=tuple(xyr_out) if right is not None else None)
    return stream, landmarks
