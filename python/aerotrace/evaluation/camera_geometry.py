"""Checks of camera calibration, timing and reference poses with epipolar geometry.

Evaluation only: these functions combine tracked pixels with the dataset's
reference poses, which an estimator must never see.

**Epipolar constraint.** A static 3D point seen by two camera poses gives
rays ``f1`` (pose 1) and ``f2`` (pose 2) with ``f2^T E f1 = 0``, where
``E = [t]x R`` and ``(R, t)`` is pose 1 seen from pose 2. The Sampson
distance (``vision.camera.sampson_distance``) measures, in pixels, how far
the two image points are from satisfying it. Its size depends on every
input at once:

* camera intrinsics and distortion (rays from pixels);
* camera-to-body extrinsics ``R_BC, p_BC``;
* the reference body poses and their timing relative to the images;
* tracking accuracy and outliers (moving objects, bad tracks).

So small errors (a fraction of a pixel) confirm all of them together, and a
deliberate error in any one input (a time shift, a wrong extrinsic) shows
up as a larger error. The constraint is blind to motion along the line of
sight of each point and degenerates with no translation; pairs with less
than ``min_baseline_m`` of camera translation are skipped.

**Body-attitude offset.** If the reference attitude carries a constant
body-frame error, ``q_ref = q_true ⊗ Exp(-δ)``, then the camera poses
computed from it are wrong in the same way, and the δ that minimizes the
epipolar error estimates it. Only the product ``R_ref Exp(δ) R_BC`` is
observable, so this cannot tell a reference offset from a camera-extrinsic
error by itself; comparing flights that share one camera calibration can.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerotrace.datasets.euroc import RawReference, resample_reference
from aerotrace.geometry import quat_exp, quat_to_rotmat
from aerotrace.types import FloatArray, IntArray
from aerotrace.vision.camera import CameraCalibration, sampson_distance

ROBUST_CAP_PX = 2.0  # errors above this count as this much in the offset fit (outlier tracks)


def camera_poses(ref: RawReference, calib: CameraCalibration, t_ns: IntArray, shift_ns: int = 0,
                 body_offset: FloatArray | None = None) -> tuple[FloatArray, FloatArray]:
    """Camera -> world poses at image times ``t_ns + shift_ns`` from the reference.

    ``body_offset`` (rad, body frame) corrects the reference attitude as
    ``q_ref ⊗ Exp(δ)``. Returns ``R_WC`` (N, 3, 3) and ``p_WC`` (N, 3).
    """
    r = resample_reference(ref, np.asarray(t_ns, dtype=np.int64) + int(shift_ns))
    R_WB = quat_to_rotmat(r.orientation)
    if body_offset is not None:
        R_WB = R_WB @ quat_to_rotmat(quat_exp(np.asarray(body_offset, dtype=np.float64)))
    return R_WB @ calib.R_BC, r.position + R_WB @ calib.p_BC


@dataclass(frozen=True)
class TrackPairs:
    """Feature correspondences between frame pairs (a, b), flattened.

    Attributes:
        frame_a, frame_b: (P,) frame indices of each pair.
        pair: (N,) which pair each correspondence belongs to.
        f_a, f_b: (N, 3) homogeneous normalized rays in frames a and b.
    """

    frame_a: IntArray
    frame_b: IntArray
    pair: IntArray
    f_a: FloatArray
    f_b: FloatArray


def build_pairs(ids: list[IntArray], rays: list[FloatArray], gap: int, stride: int = 1,
                min_common: int = 10) -> TrackPairs:
    """Correspondences between frames ``k`` and ``k + gap`` (every ``stride`` frames)."""
    fa, fb, pair, ra, rb = [], [], [], [], []
    for k in range(0, len(ids) - gap, stride):
        _, ia, ib = np.intersect1d(ids[k], ids[k + gap], return_indices=True)
        if ia.size < min_common:
            continue
        pair.append(np.full(ia.size, len(fa), dtype=np.int64))
        fa.append(k)
        fb.append(k + gap)
        ra.append(rays[k][ia])
        rb.append(rays[k + gap][ib])
    if not fa:
        raise ValueError("no frame pairs with enough common features")
    return TrackPairs(np.array(fa), np.array(fb), np.concatenate(pair), np.vstack(ra), np.vstack(rb))


def pair_errors_px(pairs: TrackPairs, R_WC: FloatArray, p_WC: FloatArray, focal_px: float,
                   min_baseline_m: float = 0.05) -> FloatArray:
    """Sampson distance (px) of every correspondence whose pair moved at least ``min_baseline_m``.

    ``R_WC, p_WC`` are indexed by frame number.
    """
    Ra, Rb = R_WC[pairs.frame_a], R_WC[pairs.frame_b]
    R_ba = np.einsum("pji,pjk->pik", Rb, Ra)  # Rb^T Ra
    t_ba = np.einsum("pji,pj->pi", Rb, p_WC[pairs.frame_a] - p_WC[pairs.frame_b])
    keep = np.linalg.norm(t_ba, axis=1) >= min_baseline_m
    tx = np.zeros((t_ba.shape[0], 3, 3))
    tx[:, 0, 1], tx[:, 0, 2], tx[:, 1, 2] = -t_ba[:, 2], t_ba[:, 1], -t_ba[:, 0]
    tx[:, 1, 0], tx[:, 2, 0], tx[:, 2, 1] = t_ba[:, 2], -t_ba[:, 1], t_ba[:, 0]
    E = tx @ R_ba
    sel = keep[pairs.pair]
    Ei = E[pairs.pair[sel]]
    fa, fb = pairs.f_a[sel], pairs.f_b[sel]
    Efa = np.einsum("nij,nj->ni", Ei, fa)
    Etfb = np.einsum("nji,nj->ni", Ei, fb)
    num = np.abs(np.sum(fb * Efa, axis=1))
    den = np.sqrt(Efa[:, 0] ** 2 + Efa[:, 1] ** 2 + Etfb[:, 0] ** 2 + Etfb[:, 1] ** 2)
    return focal_px * num / den


def stereo_errors_px(left: CameraCalibration, right: CameraCalibration, f_left: FloatArray,
                     f_right: FloatArray) -> FloatArray:
    """Sampson distance (px) of left/right matches, from the extrinsics alone (no reference)."""
    R_rl = right.R_BC.T @ left.R_BC
    t_rl = right.R_BC.T @ (left.p_BC - right.p_BC)
    tx = np.array([[0.0, -t_rl[2], t_rl[1]], [t_rl[2], 0.0, -t_rl[0]], [-t_rl[1], t_rl[0], 0.0]])
    return left.intrinsics.fx * sampson_distance(tx @ R_rl, f_left, f_right)


def robust_cost(err_px: FloatArray) -> float:
    """Mean error with each term capped at ``ROBUST_CAP_PX`` (outlier tracks count, but boundedly)."""
    return float(np.mean(np.minimum(err_px, ROBUST_CAP_PX)))


def fit_body_offset(pairs: TrackPairs, ref: RawReference, calib: CameraCalibration, t_ns: IntArray,
                    steps_deg: tuple[float, ...] = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02)) -> tuple[FloatArray, float]:
    """Constant body-frame attitude offset δ (rad) minimizing the robust epipolar cost.

    Coordinate descent: for each step size, try ±step on each axis and keep
    any improvement, until none helps; then halve to the next step. The cost
    is smooth and its minimum is shallow but unique near δ = 0 for offsets
    of a few degrees.
    """
    f = calib.intrinsics.fx

    def cost(d: FloatArray) -> float:
        R, p = camera_poses(ref, calib, t_ns, body_offset=d)
        return robust_cost(pair_errors_px(pairs, R, p, f))

    d = np.zeros(3)
    best = cost(d)
    for step in np.radians(steps_deg):
        improved = True
        while improved:
            improved = False
            for axis in range(3):
                for sign in (1.0, -1.0):
                    trial = d.copy()
                    trial[axis] += sign * step
                    c = cost(trial)
                    if c < best - 1e-12:
                        d, best, improved = trial, c, True
                        break
    return d, best
