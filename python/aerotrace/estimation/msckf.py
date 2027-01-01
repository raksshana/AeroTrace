"""Multi-State Constraint Kalman Filter (MSCKF): IMU + tracked camera features.

The filter of Mourikis & Roumeliotis (ICRA 2007), built on the 15-state
error-state filter of ``eskf3d.py``. Full derivation in
``docs/estimation_math.md`` §20. In short:

* **State.** The ESKF's IMU state, plus a sliding window of *clones*: copies
  of the body pose ``(p, q)`` at recent image times. The error state is
  ``[dp, dv, dtheta, db_a, db_g, (dp_1, dtheta_1), ..., (dp_N, dtheta_N)]``
  (15 + 6N numbers), with the same conventions as the ESKF
  (``q_true = q ⊗ Exp(dtheta)``, dtheta in the body frame).
* **Prediction.** The IMU part propagates exactly as in the ESKF. Clones do
  not move: their covariance is unchanged and their cross-covariance with
  the IMU state is carried by the IMU transition, ``P_IC <- F P_IC``.
* **New image.** The current pose is cloned. With ``J`` selecting
  ``(dp, dtheta)`` from the full error, ``P <- [[P, P J^T], [J P, J P J^T]]``.
* **Feature update.** When a feature stops being tracked (or the oldest
  clone is about to be dropped), its 3D position ``p_f`` is triangulated
  from the clone poses it was seen from. Each observation then gives a
  residual ``r = z - h(p_f, clone)`` (normalized image coordinates), and
  linearizing gives ``r ≈ H_x dx + H_f dp_f + n``. ``dp_f`` is not in the
  state, so the residual is projected onto the left null space ``A`` of
  ``H_f`` (``A^T H_f = 0``, ``A^T A = I``)::

      r_o = A^T r ≈ A^T H_x dx + A^T n

  which depends only on the state, with noise ``sigma^2 I`` still (A has
  orthonormal columns). An M-observation feature yields ``2M - 3``
  constraints on the clone poses: the camera motion must be consistent
  with one fixed 3D point.
* **Gate.** Each feature's ``r_o`` is checked against its predicted
  covariance, ``d2 = r_o^T (H_o P H_o^T + sigma^2 I)^-1 r_o``, which is
  chi-squared with ``2M - 3`` DOF for a good track and an honest filter.
  Features above the ``gate_prob`` quantile are rejected (bad tracks).
* **Stereo** (optional). A second camera's view of a feature is one more
  2-row measurement of the same clone, with that camera's mounting. Its
  baseline gives parallax without motion, so depth (and, at rest,
  velocity) becomes observable from the images.
* **Window.** At most ``max_clones`` clones are kept; when one more arrives,
  every feature seen in the oldest clone is used (if seen often enough)
  and the oldest clone is removed from the state.
* **Standing still** (optional, ``zupt_max_disparity_px > 0``). Without
  motion there is no parallax, nothing can be triangulated and the camera
  gives no updates, so the IMU would drift unchecked. When the median
  image motion of the tracked features between consecutive frames stays
  below ``zupt_max_disparity_px`` for ``zupt_min_frames`` frames in a row,
  the vehicle is taken to be at rest and a
  zero-velocity measurement ``0 = v + n`` (``n ~ N(0, zupt_velocity_std^2 I)``)
  is applied. The decision uses the images only. Requiring several frames
  matters: a vehicle moving slowly past distant walls can produce single
  frames with very little image motion.

What the camera cannot tell the filter: absolute position and heading
(rotating the whole world about gravity, or shifting it, changes no
image). Those errors stay at their initial size plus IMU drift; tilt,
velocity and the biases are observable. Linearizing every Jacobian at the
latest estimate (the standard MSCKF) breaks this in the linearized filter
and makes it overconfident in heading. With ``observability_constrained``
(default) the prediction and the camera rows are minimally adjusted so
both directions stay exactly unobservable (``constrain_transition``,
``constrain_feature_jacobians``; Hesch et al. 2014). It needs a reasonable
start: the directions come from the estimates, so a start attitude off by
degrees makes tilt converge more slowly (``docs/estimation_math.md`` §20).

The filter sees only :class:`EstimatorInputs3D` (IMU and initial estimate),
a :class:`CameraFeatureStream` and the camera calibration. No truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from aerotrace.config3d import FilterConfig3D
from aerotrace.estimation.eskf3d import (N_ERR, P_, TH, V_, NominalState, error_transition, initial_covariance, inject,
                                         process_noise)
from aerotrace.estimation.strapdown import strapdown_step
from aerotrace.geometry.fast import qexp, qmul, qnormalize, rotmat, skew3
from aerotrace.types import FloatArray, IntArray
from aerotrace.types3d import GRAVITY_W, CameraFeatureStream, EskfHistory3D, EstimatorInputs3D
from aerotrace.vision.camera import CameraCalibration

CLONE_DIM = 6  # (dp, dtheta) per clone
_POSE_IDX = np.array([0, 1, 2, 6, 7, 8])  # dp and dtheta inside the 15 IMU error states
_I3 = np.eye(3)


@dataclass(frozen=True)
class MsckfConfig:
    """Camera-update settings of the MSCKF.

    Attributes:
        pixel_std: assumed feature-position noise (px, per axis). Converted to
            normalized coordinates with the focal length ``fx``; lens
            distortion makes the true noise in normalized units slightly
            larger near the image edge, which this ignores.
        max_clones: sliding-window length (camera poses kept in the state).
        min_observations: a feature must be seen in at least this many
            clones to be used (3 gives 2*3 - 3 = 3 constraints).
        gate_prob: features whose chi-squared statistic exceeds this
            quantile (DOF ``2M - 3``) are rejected as bad tracks.
        min_parallax_deg: minimum angle between the viewing rays of a
            feature (after removing camera rotation); below it the depth is
            too uncertain to linearize around and the feature is skipped.
        min_depth_m, max_depth_m: accepted triangulated depth in every view.
        zupt_max_disparity_px: rest detection threshold on the median feature
            motion between consecutive frames (px); 0 disables it.
        zupt_min_frames: consecutive frames below the threshold before a
            zero-velocity update is applied (from that frame on).
        zupt_velocity_std: assumed velocity noise while at rest (m/s).
        observability_constrained: keep the camera from "seeing" heading and
            absolute position (which it cannot): every prediction step and
            every feature Jacobian is minimally adjusted so that these two
            directions stay unobservable (see the module notes). False gives
            the standard MSCKF, which slowly becomes overconfident in heading.
    """

    pixel_std: float = 1.0
    max_clones: int = 10
    min_observations: int = 3
    gate_prob: float = 0.99
    min_parallax_deg: float = 1.0
    min_depth_m: float = 0.2
    max_depth_m: float = 200.0
    zupt_max_disparity_px: float = 0.0
    zupt_velocity_std: float = 0.01
    zupt_min_frames: int = 3
    observability_constrained: bool = True

    def __post_init__(self) -> None:
        if not self.pixel_std > 0.0:
            raise ValueError("pixel_std must be > 0")
        if self.max_clones < 3 or self.min_observations < 3 or self.min_observations > self.max_clones + 1:
            raise ValueError("need max_clones >= 3 and 3 <= min_observations <= max_clones + 1")
        if not 0.0 < self.gate_prob < 1.0:
            raise ValueError("gate_prob must be in (0, 1)")
        if not (self.min_parallax_deg >= 0.0 and 0.0 < self.min_depth_m < self.max_depth_m):
            raise ValueError("need min_parallax_deg >= 0 and 0 < min_depth_m < max_depth_m")
        if not (self.zupt_max_disparity_px >= 0.0 and self.zupt_velocity_std > 0.0 and self.zupt_min_frames >= 1):
            raise ValueError("need zupt_max_disparity_px >= 0, zupt_velocity_std > 0, zupt_min_frames >= 1")


@dataclass(frozen=True)
class MsckfStats:
    """Per-feature diagnostics of the camera updates.

    Attributes:
        feature_d2: chi-squared statistic of every feature that reached the
            gate (accepted or not).
        feature_dof: its degrees of freedom, ``2M - 3``.
        feature_accepted: whether it passed the gate.
        feature_frame: index of the frame whose update used it.
        triangulation_failures: features skipped before the gate (too few
            views, too little parallax, bad depth or no convergence).
        accepted_per_frame: (F,) features used in each frame's update.
        zupt: (F,) True where the frame was judged at rest and a
            zero-velocity update was applied.
    """

    feature_d2: FloatArray
    feature_dof: IntArray
    feature_accepted: np.ndarray
    feature_frame: IntArray
    triangulation_failures: int
    accepted_per_frame: IntArray
    zupt: np.ndarray

    @property
    def pooled_nis_per_dof(self) -> float:
        """``sum d2 / sum dof`` over all gated features: 1 for an honest filter and good tracks."""
        return float(self.feature_d2.sum() / max(int(self.feature_dof.sum()), 1))


# --------------------------------------------------------------------------- chi-squared quantile

def _chi2_cdf(x: float, k: int) -> float:
    """Chi-squared CDF with k DOF: regularized lower incomplete gamma P(k/2, x/2)."""
    if x <= 0.0:
        return 0.0
    a, y = 0.5 * k, 0.5 * x
    log_pre = -y + a * math.log(y) - math.lgamma(a)
    if y < a + 1.0:  # series
        term = total = 1.0 / a
        n = 1
        while abs(term) > abs(total) * 1e-16:
            term *= y / (a + n)
            total += term
            n += 1
        return min(1.0, total * math.exp(log_pre))
    # continued fraction for the upper tail (modified Lentz)
    tiny = 1e-300
    b = y + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return max(0.0, 1.0 - math.exp(log_pre) * h)


@lru_cache(maxsize=512)
def chi2_quantile(dof: int, prob: float) -> float:
    """Quantile of chi-squared with ``dof`` degrees of freedom, by bisection."""
    if dof < 1 or not 0.0 < prob < 1.0:
        raise ValueError("need dof >= 1 and prob in (0, 1)")
    lo, hi = 0.0, float(dof) + 10.0
    while _chi2_cdf(hi, dof) < prob:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _chi2_cdf(mid, dof) < prob:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * hi:
            break
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- geometry

def triangulate(R_WC: FloatArray, p_WC: FloatArray, xy: FloatArray, cfg: MsckfConfig,
                iterations: int = 10) -> FloatArray | None:
    """3D point (world) seen at normalized coordinates ``xy`` (M, 2) from camera poses.

    Linear start: the point closest to all viewing rays (least squares on
    ``(I - d d^T)(p - c) = 0``). Then Gauss-Newton on the reprojection
    error. Returns None if the rays are nearly parallel (``min_parallax_deg``),
    any depth falls outside ``[min_depth_m, max_depth_m]`` or it does not converge.
    """
    rays = np.einsum("mij,mj->mi", R_WC, np.column_stack([xy, np.ones(len(xy))]))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    if np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1.0, 1.0))) < cfg.min_parallax_deg:
        return None
    proj = _I3[None] - rays[:, :, None] * rays[:, None, :]
    A, b = proj.sum(axis=0), np.einsum("mij,mj->i", proj, p_WC)
    try:
        p = np.linalg.solve(A, b)
        for _ in range(iterations):
            pc = np.einsum("mji,mj->mi", R_WC, p - p_WC)  # R_WC^T (p - c)
            z = pc[:, 2]
            if np.any(z <= cfg.min_depth_m):
                return None
            r = xy - pc[:, :2] / z[:, None]
            Jh = np.zeros((len(xy), 2, 3))
            Jh[:, 0, 0] = Jh[:, 1, 1] = 1.0 / z
            Jh[:, :, 2] = -pc[:, :2] / (z * z)[:, None]
            J = np.einsum("mab,mcb->mac", Jh, R_WC)  # Jh @ R_WC^T
            dp = np.linalg.solve(np.einsum("mai,maj->ij", J, J), np.einsum("mai,ma->i", J, r))
            p = p + dp
            if np.linalg.norm(dp) < 1e-10 * (1.0 + np.linalg.norm(p)):
                break
    except np.linalg.LinAlgError:
        return None
    depth = np.einsum("mji,mj->mi", R_WC, p - p_WC)[:, 2]
    if not np.all(np.isfinite(p)) or np.any(depth < cfg.min_depth_m) or np.any(depth > cfg.max_depth_m):
        return None
    return p


def feature_jacobians(R_WB: FloatArray, p_WB: FloatArray, R_BC: FloatArray, p_BC: FloatArray,
                      p_f: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Predicted observations of world point ``p_f`` from M body poses, and their Jacobians.

    With ``u = R_WB^T (p_f - p_WB)`` (point in the body frame) and
    ``p_C = R_BC^T (u - p_BC)``, the observation is ``h = (X/Z, Y/Z)`` of
    ``p_C``. Perturbing the clone (``p + dp``, ``R Exp(dtheta)``) gives
    ``du = -R^T dp + [u]x dtheta``, so::

        dh/d(dp)     = Jh (-R_BC^T R_WB^T)
        dh/d(dtheta) = Jh (R_BC^T [u]x)
        dh/d(p_f)    = Jh (R_BC^T R_WB^T)

    with ``Jh = 1/Z [[1, 0, -X/Z], [0, 1, -Y/Z]]``.

    Returns ``z_hat`` (M, 2), ``H_clone`` (M, 2, 6) w.r.t. ``(dp, dtheta)``
    of each clone, ``H_f`` (M, 2, 3).
    """
    u = np.einsum("mji,mj->mi", R_WB, p_f - p_WB)
    pc = (u - p_BC) @ R_BC  # rows: R_BC^T (u - p_BC)
    z = pc[:, 2]
    Jh = np.zeros((len(u), 2, 3))
    Jh[:, 0, 0] = Jh[:, 1, 1] = 1.0 / z
    Jh[:, :, 2] = -pc[:, :2] / (z * z)[:, None]
    JhC = Jh @ R_BC.T  # Jh R_BC^T
    Hf = np.einsum("mab,mcb->mac", JhC, R_WB)  # JhC R_WB^T
    ux = np.zeros((len(u), 3, 3))
    ux[:, 0, 1], ux[:, 0, 2], ux[:, 1, 2] = -u[:, 2], u[:, 1], -u[:, 0]
    ux[:, 1, 0], ux[:, 2, 0], ux[:, 2, 1] = u[:, 2], -u[:, 1], u[:, 0]
    Hc = np.concatenate([-Hf, JhC @ ux], axis=2)
    return pc[:, :2] / z[:, None], Hc, Hf


# --------------------------------------------------------------------------- filter

@dataclass
class _Clone:
    cid: int
    p: FloatArray
    q: FloatArray
    p_lin: FloatArray  # pose estimate when the clone was taken (its null-space linearization point)
    R_lin: FloatArray


def _project_out(A: FloatArray, u: FloatArray, w: FloatArray) -> FloatArray:
    """Smallest change to ``A`` (Frobenius norm) that makes ``A u = w``."""
    return A - np.outer(A @ u - w, u / (u @ u))


def constrain_transition(F: FloatArray, lin_old: tuple[FloatArray, FloatArray, FloatArray],
                         lin_new: tuple[FloatArray, FloatArray, FloatArray], dt: float) -> FloatArray:
    """Adjust the IMU transition so it carries the heading direction from one step to the next.

    Rotating the whole world by a small angle ``a`` about gravity changes the
    error state by ``a * N(x)`` with
    ``N = [-[p]x g, -[v]x g, R^T g, 0, 0]`` (dp, dv, dtheta, biases). The
    true system maps ``N(x_k)`` to ``N(x_k+1)``; ``F`` evaluated at updated
    estimates does not quite, which lets updates leak heading information.
    With ``lin = (p, v, R)`` the propagated estimates at both ends, set
    ``F_thth = R_new^T R_old`` and change ``F_vth``, ``F_pth`` minimally so
    that ``F N(lin_old) = N(lin_new)`` holds exactly (the other blocks
    already satisfy it: ``F_pp = F_vv = I``, ``F_pv = dt I``).
    Shifting the world (translation) is preserved by ``F`` already.
    """
    p0, v0, R0 = lin_old
    p1, v1, R1 = lin_new
    g = GRAVITY_W
    u = R0.T @ g
    F = F.copy()
    F[TH, TH] = R1.T @ R0
    F[V_, TH] = _project_out(F[V_, TH], u, skew3(v0 - v1) @ g)
    F[P_, TH] = _project_out(F[P_, TH], u, skew3(p0 + dt * v0 - p1) @ g)
    return F


def constrain_feature_jacobians(Hc: FloatArray, p_lin: FloatArray, R_lin: FloatArray, p_f: FloatArray
                                ) -> tuple[FloatArray, FloatArray]:
    """Make each observation blind to a world rotation about gravity and a world shift.

    For clone ``(dp, dtheta)`` and feature ``dp_f``, a world shift is
    ``(I, 0; I)`` and a small rotation about gravity is
    ``(-[p_c]x g, R_c^T g; -[p_f]x g)``. The image cannot change under
    either, so ``H_f = -H_p`` (shift) and ``H_c u = 0`` with
    ``u = ([p_f - p_c]x g, R_c^T g)`` (rotation, after using ``H_f = -H_p``).
    ``Hc`` (M, 2, 6) is changed minimally to satisfy this at the clones'
    linearization points; ``H_f`` follows. Returns ``(Hc, Hf)``.
    """
    g = GRAVITY_W
    Hc = Hc.copy()
    for j in range(Hc.shape[0]):
        u = np.concatenate([skew3(p_f - p_lin[j]) @ g, R_lin[j].T @ g])
        Hc[j] = _project_out(Hc[j], u, np.zeros(2))
    return Hc, -Hc[:, :, :3]


def _augment(P: FloatArray) -> FloatArray:
    """Append a clone of the current pose: ``[[P, P J^T], [J P, J P J^T]]``."""
    n = P.shape[0]
    out = np.empty((n + CLONE_DIM, n + CLONE_DIM))
    out[:n, :n] = P
    out[:n, n:] = P[:, _POSE_IDX]
    out[n:, :n] = P[_POSE_IDX, :]
    out[n:, n:] = P[np.ix_(_POSE_IDX, _POSE_IDX)]
    return out


def _drop_oldest_clone(P: FloatArray) -> FloatArray:
    keep = np.r_[0:N_ERR, N_ERR + CLONE_DIM:P.shape[0]]
    return P[np.ix_(keep, keep)]


class _Gate:
    def __init__(self) -> None:
        self.d2: list[float] = []
        self.dof: list[int] = []
        self.ok: list[bool] = []
        self.frame: list[int] = []
        self.tri_fail = 0


def _feature_rows(obs: list[tuple[int, FloatArray, FloatArray | None]], clones: list[_Clone], col: dict[int, int],
                  P: FloatArray, calibs: tuple[CameraCalibration, ...], sigma: float, mc: MsckfConfig, gate: _Gate,
                  frame: int) -> tuple[FloatArray, FloatArray] | None:
    """Null-space-projected residual and Jacobian of one feature, or None (skipped or gated).

    ``obs``: (clone id, left xy, right xy or None) per frame the feature was
    seen in. Every camera view is one 2-row measurement. Right-camera rows
    are scaled by ``fx_right / fx_left`` so that all rows have the same
    noise ``sigma`` (``pixel_std`` in normalized left-camera units).
    """
    meas = [(col[cid], 0, z) for cid, z, _ in obs] + [(col[cid], 1, zr) for cid, _, zr in obs if zr is not None]
    ci = np.array([m[0] for m in meas])
    cam = np.array([m[1] for m in meas])
    xy = np.array([m[2] for m in meas])
    R_WB = np.array([rotmat(clones[i].q) for i in ci])
    p_WB = np.array([clones[i].p for i in ci])
    R_BC = np.array([calibs[c].R_BC for c in cam])
    p_BC = np.array([calibs[c].p_BC for c in cam])
    R_WC = R_WB @ R_BC
    p_WC = p_WB + (R_WB @ p_BC[:, :, None])[:, :, 0]
    p_f = triangulate(R_WC, p_WC, xy, mc)
    if p_f is None:
        gate.tri_fail += 1
        return None
    m = len(meas)
    z_hat, Hc, Hf = np.empty((m, 2)), np.empty((m, 2, CLONE_DIM)), np.empty((m, 2, 3))
    for c in np.unique(cam):
        k = cam == c
        z_hat[k], Hc[k], Hf[k] = feature_jacobians(R_WB[k], p_WB[k], calibs[c].R_BC, calibs[c].p_BC, p_f)
    if mc.observability_constrained:
        Hc, Hf = constrain_feature_jacobians(Hc, np.array([clones[i].p_lin for i in ci]),
                                             np.array([clones[i].R_lin for i in ci]), p_f)
    w = np.array([calibs[c].intrinsics.fx / calibs[0].intrinsics.fx for c in cam])
    r = ((xy - z_hat) * w[:, None]).ravel()
    Hc, Hf = Hc * w[:, None, None], Hf * w[:, None, None]
    Hx = np.zeros((2 * m, P.shape[0]))
    for j, i in enumerate(ci):
        c0 = N_ERR + CLONE_DIM * i
        Hx[2 * j:2 * j + 2, c0:c0 + CLONE_DIM] = Hc[j]
    Q, _ = np.linalg.qr(Hf.reshape(2 * m, 3), mode="complete")
    A = Q[:, 3:]
    r_o, H_o = A.T @ r, A.T @ Hx
    S = H_o @ P @ H_o.T + sigma**2 * np.eye(2 * m - 3)
    d2 = float(r_o @ np.linalg.solve(S, r_o))
    ok = d2 <= chi2_quantile(2 * m - 3, mc.gate_prob)
    gate.d2.append(d2)
    gate.dof.append(2 * m - 3)
    gate.ok.append(bool(ok))
    gate.frame.append(frame)
    return (r_o, H_o) if ok else None


def _update(x: NominalState, clones: list[_Clone], P: FloatArray, rows: list[tuple[FloatArray, FloatArray]],
            noise_var: float) -> tuple[NominalState, FloatArray]:
    """Stacked EKF update (noise ``noise_var * I``); injects into the IMU state and the clones."""
    r = np.concatenate([a for a, _ in rows])
    H = np.vstack([b for _, b in rows])
    if H.shape[0] > H.shape[1]:  # QR compression: same information, at most dim(P) rows
        Qr, H = np.linalg.qr(H, mode="reduced")
        r = Qr.T @ r
    R = noise_var * np.eye(H.shape[0])
    PHt = P @ H.T
    S = H @ PHt + R
    K = np.linalg.solve(0.5 * (S + S.T), PHt.T).T
    dx = K @ r
    IKH = np.eye(P.shape[0]) - K @ H
    P = IKH @ P @ IKH.T + K @ R @ K.T
    x = inject(x, dx[:N_ERR])
    G = np.eye(P.shape[0])
    G[TH, TH] = _I3 - skew3(0.5 * dx[TH])
    for i, c in enumerate(clones):
        c0 = N_ERR + CLONE_DIM * i
        c.p = c.p + dx[c0:c0 + 3]
        dth = dx[c0 + 3:c0 + 6]
        c.q = qnormalize(qmul(c.q, qexp(dth)))
        G[c0 + 3:c0 + 6, c0 + 3:c0 + 6] = _I3 - skew3(0.5 * dth)
    P = G @ P @ G.T
    return x, 0.5 * (P + P.T)


def run_msckf(inputs: EstimatorInputs3D, features: CameraFeatureStream, calib: CameraCalibration,
              fc: FilterConfig3D, mc: MsckfConfig, label: str = "MSCKF",
              calib_right: CameraCalibration | None = None) -> tuple[EskfHistory3D, MsckfStats]:
    """Replay IMU and camera features through the MSCKF.

    At each IMU time: predict; if a frame was taken at exactly that time,
    clone the pose, add its features to their tracks, update with the
    finished tracks, and drop the oldest clone if the window is over-full.
    Frames must lie on the IMU grid. Position fixes are not used (pass
    inputs without them). The returned history has the IMU part of P;
    ``updated`` marks frames with at least one accepted feature; the
    innovation fields are NaN (camera residuals are per feature, in ``MsckfStats``).

    Stereo: if ``features.xy_right`` is given, ``calib_right`` must be too;
    every right-camera view of a feature adds a measurement (same clone
    pose, the right camera's mounting).
    """
    imu, ini = inputs.imu, inputs.initial
    if len(inputs.fixes):
        raise ValueError("run_msckf uses camera features only; pass inputs without position fixes")
    if (features.xy_right is None) != (calib_right is None):
        raise ValueError("stereo needs both features.xy_right and calib_right")
    calibs = (calib,) if calib_right is None else (calib, calib_right)
    n = imu.t_ns.size
    frame_at = np.full(n, -1, dtype=np.int64)
    if len(features):
        k = np.searchsorted(imu.t_ns, features.t_ns)
        if np.any(k >= n) or np.any(imu.t_ns[np.minimum(k, n - 1)] != features.t_ns):
            raise ValueError("camera frame timestamps must lie on the IMU grid")
        frame_at[k] = np.arange(len(features))
    sigma = mc.pixel_std / calib.intrinsics.fx

    out = {key: np.empty((n, 3)) for key in ("p", "v", "ba", "bg")}
    out_q, out_P = np.empty((n, 4)), np.empty((n, N_ERR, N_ERR))
    updated = np.zeros(n, dtype=bool)
    accepted_per_frame = np.zeros(len(features), dtype=np.int64)
    zupt = np.zeros(len(features), dtype=bool)
    still_frames = 0

    x: NominalState = (ini.position.copy(), ini.velocity.copy(), ini.orientation.copy(),
                       np.zeros(3) if ini.accel_bias is None else ini.accel_bias.copy(),
                       np.zeros(3) if ini.gyro_bias is None else ini.gyro_bias.copy())
    P = initial_covariance(inputs, fc)
    clones: list[_Clone] = []
    tracks: dict[int, list[tuple[int, FloatArray, FloatArray | None]]] = {}
    gate = _Gate()
    next_cid = 0
    dts = np.diff(imu.t_ns) / 1e9
    q_cache: dict[float, FloatArray] = {}
    lin = (x[0].copy(), x[1].copy(), rotmat(x[2]))  # last propagated (p, v, R): the null-space linearization point
    for k in range(n):
        if k > 0:
            dt = dts[k - 1]
            Qd = q_cache.get(dt)
            if Qd is None:
                Qd = q_cache[dt] = process_noise(fc, dt)
            p, v, q, ba, bg = x
            f0, f1 = imu.accel[k - 1] - ba, imu.accel[k] - ba
            w0, w1 = imu.gyro[k - 1] - bg, imu.gyro[k] - bg
            p1, v1, q1 = strapdown_step(p, v, q, f0, w0, f1, w1, dt)
            F = error_transition(q, q1, f0, f1, 0.5 * (w0 + w1), dt)
            if mc.observability_constrained:
                lin_new = (p1, v1, rotmat(q1))
                F = constrain_transition(F, lin, lin_new, dt)
                lin = lin_new
            P[:N_ERR, :N_ERR] = F @ P[:N_ERR, :N_ERR] @ F.T + Qd
            if P.shape[0] > N_ERR:
                P[:N_ERR, N_ERR:] = F @ P[:N_ERR, N_ERR:]
                P[N_ERR:, :N_ERR] = P[:N_ERR, N_ERR:].T
            x = (p1, v1, q1, ba, bg)
        f = frame_at[k]
        if f >= 0:
            P = _augment(P)
            clones.append(_Clone(next_cid, x[0].copy(), x[2].copy(), lin[0].copy(), lin[2].copy()))
            next_cid += 1
            ids, xy = features.ids[f], features.xy[f]
            if mc.zupt_max_disparity_px > 0.0 and f > 0:
                _, ia, ib = np.intersect1d(features.ids[f - 1], ids, return_indices=True)
                still = ia.size >= 10 and (np.median(np.linalg.norm(xy[ib] - features.xy[f - 1][ia], axis=1))
                                           * calib.intrinsics.fx < mc.zupt_max_disparity_px)
                still_frames = still_frames + 1 if still else 0
                if still_frames >= mc.zupt_min_frames:
                    Hv = np.zeros((3, P.shape[0]))
                    Hv[:, 3:6] = _I3
                    x, P = _update(x, clones, P, [(-x[1], Hv)], mc.zupt_velocity_std**2)
                    zupt[f] = True
            xr = features.xy_right[f] if features.xy_right is not None else None
            for j, (fid, z) in enumerate(zip(ids.tolist(), xy)):
                zr = None if xr is None or np.isnan(xr[j, 0]) else xr[j]
                tracks.setdefault(fid, []).append((clones[-1].cid, z, zr))
            seen = set(ids.tolist())
            finished = [fid for fid in tracks if fid not in seen]
            use = [fid for fid in finished if len(tracks[fid]) >= mc.min_observations]
            for fid in finished:
                if len(tracks[fid]) < mc.min_observations:
                    del tracks[fid]
            marginalize = len(clones) > mc.max_clones
            if marginalize:
                oldest = clones[0].cid
                use += [fid for fid, obs in tracks.items()
                        if fid in seen and obs[0][0] == oldest and len(obs) >= mc.min_observations]
            col = {c.cid: i for i, c in enumerate(clones)}
            rows = [r for fid in use
                    if (r := _feature_rows(tracks.pop(fid), clones, col, P, calibs, sigma, mc, gate, int(f))) is not None]
            if rows:
                x, P = _update(x, clones, P, rows, sigma**2)
                updated[k] = True
                accepted_per_frame[f] = len(rows)
            if marginalize:
                oldest = clones.pop(0).cid
                P = _drop_oldest_clone(P)
                for fid in list(tracks):
                    obs = tracks[fid]
                    if obs[0][0] == oldest:
                        obs.pop(0)
                        if not obs:
                            del tracks[fid]
        out["p"][k], out["v"][k], out_q[k], out["ba"][k], out["bg"][k] = x
        out_P[k] = P[:N_ERR, :N_ERR]
    hist = EskfHistory3D(label=label, t_ns=imu.t_ns.copy(), position=out["p"], velocity=out["v"],
                         orientation=out_q, accel_bias=out["ba"], gyro_bias=out["bg"], P=out_P, updated=updated,
                         innovation=np.full((n, 3), np.nan), S=np.full((n, 3, 3), np.nan), nis=np.full(n, np.nan))
    stats = MsckfStats(feature_d2=np.array(gate.d2), feature_dof=np.array(gate.dof, dtype=np.int64),
                       feature_accepted=np.array(gate.ok, dtype=bool), feature_frame=np.array(gate.frame, dtype=np.int64),
                       triangulation_failures=gate.tri_fail, accepted_per_frame=accepted_per_frame, zupt=zupt)
    return hist, stats
