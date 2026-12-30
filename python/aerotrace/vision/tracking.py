"""Feature tracking for camera aiding (needs OpenCV: the optional ``vision`` extra).

Front end only: it turns images into pixel tracks and never sees poses,
the IMU or the reference. Two operations:

* **Temporal tracking** (:class:`KltTracker`): Shi-Tomasi corners, followed
  from frame to frame by pyramidal Lucas-Kanade optical flow. A track is
  kept only if tracking it back from the new frame lands within
  ``fb_max_px`` of where it started (forward-backward check); this removes
  most tracks that jumped to a different but similar-looking patch.
  New corners are detected away from existing tracks to keep about
  ``max_features`` spread over the image.
* **Stereo matching** (:func:`match_stereo`): the same flow from the left
  image into the right one, with the same forward-backward check.

The choice of corner detector and flow is the standard KLT front end used
by filter-based visual-inertial odometry (e.g. MSCKF implementations).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from aerotrace.types import FloatArray, IntArray


def decode_png(data: bytes) -> np.ndarray:
    """PNG bytes -> 8-bit greyscale image (H, W)."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("could not decode image")
    return img


@dataclass(frozen=True)
class TrackerParams:
    """KLT front-end settings (pixels unless stated)."""

    max_features: int = 150
    quality: float = 0.01  # Shi-Tomasi: fraction of the strongest corner's score
    min_distance: int = 20  # minimum spacing between features
    window: int = 21  # Lucas-Kanade window size (odd)
    levels: int = 3  # pyramid levels above full resolution
    fb_max_px: float = 0.5  # forward-backward disagreement limit
    border: int = 8  # discard features this close to the image edge


@dataclass(frozen=True)
class FrameFeatures:
    """Features in one frame: persistent ids and pixel positions (N, 2)."""

    ids: IntArray
    uv: FloatArray


def _flow(img0: np.ndarray, img1: np.ndarray, uv0: FloatArray, p: TrackerParams,
          init: FloatArray | None = None) -> tuple[FloatArray, np.ndarray]:
    """Track uv0 from img0 into img1 with a forward-backward check."""
    if uv0.shape[0] == 0:
        return uv0.copy(), np.zeros(0, dtype=bool)
    lk = dict(winSize=(p.window, p.window), maxLevel=p.levels,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    pts0 = uv0.astype(np.float32).reshape(-1, 1, 2)
    flags = 0
    if init is not None:
        flags = cv2.OPTFLOW_USE_INITIAL_FLOW
        pts1 = init.astype(np.float32).reshape(-1, 1, 2).copy()
    else:
        pts1 = None
    pts1, st1, _ = cv2.calcOpticalFlowPyrLK(img0, img1, pts0, pts1, flags=flags, **lk)
    back, st0, _ = cv2.calcOpticalFlowPyrLK(img1, img0, pts1, pts0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
    uv1 = pts1.reshape(-1, 2).astype(np.float64)
    fb = np.linalg.norm(back.reshape(-1, 2) - uv0, axis=1)
    h, w = img1.shape
    inside = ((uv1[:, 0] >= p.border) & (uv1[:, 1] >= p.border)
              & (uv1[:, 0] <= w - 1 - p.border) & (uv1[:, 1] <= h - 1 - p.border))
    ok = (st1.ravel() == 1) & (st0.ravel() == 1) & (fb < p.fb_max_px) & inside
    return uv1, ok


@dataclass
class KltTracker:
    """Frame-to-frame KLT tracker with persistent feature ids."""

    params: TrackerParams = field(default_factory=TrackerParams)
    _prev_img: np.ndarray | None = None
    _ids: IntArray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    _uv: FloatArray = field(default_factory=lambda: np.zeros((0, 2)))
    _next_id: int = 0

    def track(self, img: np.ndarray) -> FrameFeatures:
        """Process the next image; returns the features visible in it."""
        p = self.params
        if self._prev_img is not None and self._uv.shape[0] > 0:
            uv, ok = _flow(self._prev_img, img, self._uv, p)
            self._ids, self._uv = self._ids[ok], uv[ok]
        need = p.max_features - self._uv.shape[0]
        if need > 0:
            mask = np.full(img.shape, 255, dtype=np.uint8)
            mask[:p.border, :] = mask[-p.border:, :] = 0
            mask[:, :p.border] = mask[:, -p.border:] = 0
            for u, v in self._uv:
                cv2.circle(mask, (int(round(u)), int(round(v))), p.min_distance, 0, -1)
            new = cv2.goodFeaturesToTrack(img, maxCorners=need, qualityLevel=p.quality,
                                          minDistance=p.min_distance, mask=mask)
            if new is not None:
                new = new.reshape(-1, 2).astype(np.float64)
                ids = np.arange(self._next_id, self._next_id + new.shape[0], dtype=np.int64)
                self._next_id += new.shape[0]
                self._ids = np.concatenate([self._ids, ids])
                self._uv = np.vstack([self._uv, new])
        self._prev_img = img
        return FrameFeatures(ids=self._ids.copy(), uv=self._uv.copy())


def match_stereo(left: np.ndarray, right: np.ndarray, uv_left: FloatArray,
                 params: TrackerParams | None = None) -> tuple[FloatArray, np.ndarray]:
    """Find left-image features in the right image. Returns (uv_right, ok mask)."""
    return _flow(left, right, uv_left, params or TrackerParams())
