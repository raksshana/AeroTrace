"""Feature tracks from EuRoC images (needs the ``vision`` extra).

Runs the KLT tracker (``vision/tracking.py``) on one camera over a time
window and returns a :class:`CameraFeatureStream`: undistorted normalized
coordinates from the camera's lens model, timestamps rebased to the run
start. Images only: no IMU, no reference.
"""

from __future__ import annotations

import numpy as np

from aerotrace.datasets.euroc import EurocCamera
from aerotrace.types3d import CameraFeatureStream
from aerotrace.vision.tracking import KltTracker, TrackerParams, decode_png


def track_euroc(cam: EurocCamera, t0_ns: int, t_end_ns: int, params: TrackerParams | None = None
                ) -> CameraFeatureStream:
    """Track features in frames with ``t0_ns <= t <= t_end_ns`` (absolute dataset time).

    Returned times are ``t - t0_ns``. Points the lens model cannot undistort
    are dropped.
    """
    tracker = KltTracker(params or TrackerParams())
    intr = cam.calibration.intrinsics
    frames = np.flatnonzero((cam.t_ns >= t0_ns) & (cam.t_ns <= t_end_ns))
    if frames.size == 0:
        raise ValueError("no camera frames in the requested window")
    t, ids, xy = [], [], []
    for i in frames:
        ff = tracker.track(decode_png(cam.read_png(int(i))))
        n = intr.pixel_to_normalized(ff.uv)
        ok = np.all(np.isfinite(n), axis=1)
        t.append(int(cam.t_ns[i]) - t0_ns)
        ids.append(ff.ids[ok])
        xy.append(n[ok])
    return CameraFeatureStream(np.array(t, dtype=np.int64), tuple(ids), tuple(xy))
