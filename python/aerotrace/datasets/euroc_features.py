"""Feature tracks from EuRoC images (needs the ``vision`` extra).

Runs the KLT tracker (``vision/tracking.py``) on one camera over a time
window and returns a :class:`CameraFeatureStream`: undistorted normalized
coordinates from the camera's lens model, timestamps rebased to the run
start. Images only: no IMU, no reference.

Stereo (``cam_right`` given): every tracked left feature is also searched
for in the right image taken at the same instant (KLT from the left image,
with the forward-backward check), and the match is kept only if it agrees
with the calibrated left/right geometry: its Sampson distance from the
epipolar constraint must be below ``max_epipolar_px``. Features without an
accepted match get a NaN row in ``xy_right``.
"""

from __future__ import annotations

import numpy as np

from aerotrace.datasets.euroc import EurocCamera
from aerotrace.types3d import CameraFeatureStream
from aerotrace.vision.camera import essential, relative_pose, sampson_distance
from aerotrace.vision.tracking import KltTracker, TrackerParams, decode_png, match_stereo


def track_euroc(cam: EurocCamera, t0_ns: int, t_end_ns: int, params: TrackerParams | None = None,
                cam_right: EurocCamera | None = None, max_epipolar_px: float = 1.0) -> CameraFeatureStream:
    """Track features in frames with ``t0_ns <= t <= t_end_ns`` (absolute dataset time).

    Returned times are ``t - t0_ns``. Points the lens model cannot undistort
    are dropped. With ``cam_right``, a right image must exist at every left
    frame time (EuRoC's cameras are hardware-synchronized).
    """
    p = params or TrackerParams()
    tracker = KltTracker(p)
    intr = cam.calibration.intrinsics
    frames = np.flatnonzero((cam.t_ns >= t0_ns) & (cam.t_ns <= t_end_ns))
    if frames.size == 0:
        raise ValueError("no camera frames in the requested window")
    if cam_right is not None:
        right_idx = np.searchsorted(cam_right.t_ns, cam.t_ns[frames])
        if np.any(right_idx >= len(cam_right)) or np.any(cam_right.t_ns[np.minimum(right_idx, len(cam_right) - 1)]
                                                         != cam.t_ns[frames]):
            raise ValueError("right camera has no image at some left frame time")
        cl, cr = cam.calibration, cam_right.calibration
        E = essential(*relative_pose(cl.R_BC, cl.p_BC, cr.R_BC, cr.p_BC))  # f_right^T E f_left = 0
    t, ids, xy, xy_r = [], [], [], []
    for j, i in enumerate(frames):
        img = decode_png(cam.read_png(int(i)))
        ff = tracker.track(img)
        n = intr.pixel_to_normalized(ff.uv)
        ok = np.all(np.isfinite(n), axis=1)
        t.append(int(cam.t_ns[i]) - t0_ns)
        ids.append(ff.ids[ok])
        xy.append(n[ok])
        if cam_right is not None:
            uv_l = ff.uv[ok]
            uv_r, matched = match_stereo(img, decode_png(cam_right.read_png(int(right_idx[j]))), uv_l, p)
            nr = np.full((uv_l.shape[0], 2), np.nan)
            nr[matched] = cam_right.calibration.intrinsics.pixel_to_normalized(uv_r[matched])
            good = matched & np.all(np.isfinite(nr), axis=1)
            d = sampson_distance(E, np.column_stack([n[ok][good], np.ones(good.sum())]),
                                 np.column_stack([nr[good], np.ones(good.sum())])) * intr.fx
            keep = np.zeros_like(good)
            keep[np.flatnonzero(good)[d < max_epipolar_px]] = True
            nr[~keep] = np.nan
            xy_r.append(nr)
    return CameraFeatureStream(np.array(t, dtype=np.int64), tuple(ids), tuple(xy),
                               xy_right=tuple(xy_r) if cam_right is not None else None)
