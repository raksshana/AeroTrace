"""3D error-state Kalman filter (ESKF): IMU prediction + position-fix correction.

Two layers (full derivation in ``docs/estimation_math.md`` §16):

* **Nominal state** ``x = (p, v, q, b_a, b_g)``: position and velocity in W,
  orientation (body -> world quaternion), accelerometer and gyro bias
  estimates. Propagated with the full nonlinear strapdown equations
  (``strapdown.strapdown_step``) using bias-corrected IMU samples.
* **Error state** ``dx = (dp, dv, dtheta, db_a, db_g)`` (15 numbers) with

      p_true = p + dp,  v_true = v + dv,  q_true = q ⊗ Exp(dtheta),
      b_a,true = b_a + db_a,  b_g,true = b_g + db_g.

  ``dtheta`` is a small rotation in the *body* frame. The error is small, so
  its dynamics are linear and a standard Kalman filter tracks its mean (0
  between updates) and covariance P (15x15).

Error dynamics (continuous time, from linearizing the strapdown equations
around the nominal state; ``f = f_m - b_a``, ``w = w_m - b_g``)::

    dp'      = dv
    dv'      = -R [f]x dtheta - R db_a - R n_a
    dtheta'  = -[w]x dtheta - db_g - n_g
    db_a'    = n_ba            db_g' = n_bg

Discretized by differentiating the actual trapezoidal step (``F`` below).
A test checks F against a numerical Jacobian of the nonlinear step.

Measurement: a position fix ``z = p_true + noise`` gives ``H = [I 0 0 0 0]``
and innovation ``y = z - p``. After the update the error estimate is
injected into the nominal state and P is mapped through the reset Jacobian
(the error is now defined around the corrected nominal state).

The filter receives only :class:`EstimatorInputs3D` (no truth).
"""

from __future__ import annotations

import numpy as np

from aerotrace.config3d import FilterConfig3D
from aerotrace.estimation.strapdown import strapdown_step
from aerotrace.geometry import quat_exp, quat_multiply, quat_normalize, quat_to_rotmat, skew
from aerotrace.types import FloatArray
from aerotrace.types3d import EskfHistory3D, EstimatorInputs3D

N_ERR = 15
P_, V_, TH, BA, BG = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15)
_I3 = np.eye(3)

NominalState = tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]  # p, v, q, b_a, b_g


def error_transition(q0: FloatArray, q1: FloatArray, f0: FloatArray, f1: FloatArray, w_mid: FloatArray,
                     dt: float) -> FloatArray:
    """Discrete error-state transition F (15x15) for one trapezoidal step.

    Obtained by differentiating the actual step (``strapdown.strapdown_step``)
    with respect to the error state, so F matches the nonlinear propagation
    of small errors to first order in the *errors* (no approximation in dt):

    * attitude: ``q1 = q0 ⊗ Exp(w dt)`` with ``w = w_mid = (w0+w1)/2 - b_g``
      gives ``dtheta1 = Exp(w dt)^T dtheta0 - Jr(w dt) dt db_g``, with the
      SO(3) right Jacobian ``Jr(phi) ≈ I - [phi]x / 2`` (|phi| ~ 1e-3 here);
    * velocity: ``a = (R0 f0 + R1 f1)/2 + g`` and
      ``R(q ⊗ Exp(d)) f ≈ R f - R [f]x d``, so
      ``da = -(R0[f0]x dtheta0 + R1[f1]x dtheta1)/2 - (R0 + R1) db_a / 2``;
    * position: ``p1 = p0 + v0 dt + a dt^2/2``.

    Args:
        q0, q1: nominal orientation at the start and end of the step.
        f0, f1: bias-corrected specific force at both ends (body frame).
        w_mid: bias-corrected mean angular rate over the step.
        dt: step length (s).
    """
    R0, R1 = quat_to_rotmat(q0), quat_to_rotmat(q1)
    Phi = quat_to_rotmat(quat_exp(w_mid * dt)).T  # d(dtheta1)/d(dtheta0)
    Jr_dt = (_I3 - 0.5 * skew(w_mid * dt)) * dt  # -d(dtheta1)/d(db_g)
    A0, A1 = R0 @ skew(f0), R1 @ skew(f1)
    F = np.eye(N_ERR)
    F[TH, TH] = Phi
    F[TH, BG] = -Jr_dt
    F[V_, TH] = -0.5 * (A0 + A1 @ Phi) * dt
    F[V_, BA] = -0.5 * (R0 + R1) * dt
    F[V_, BG] = 0.5 * (A1 @ Jr_dt) * dt
    F[P_, V_] = _I3 * dt
    F[P_, TH] = 0.5 * dt * F[V_, TH]
    F[P_, BA] = 0.5 * dt * F[V_, BA]
    F[P_, BG] = 0.5 * dt * F[V_, BG]
    return F


def process_noise(cfg: FilterConfig3D, dt: float) -> FloatArray:
    """Discrete process-noise covariance Q (15x15) for one step.

    IMU noise is specified per sample (std sigma at the IMU rate), i.e. a
    white-noise density sigma^2 * dt_imu; over a step of dt = dt_imu the
    velocity picks up variance sigma_a^2 dt^2 and the attitude sigma_g^2 dt^2
    per axis (isotropic noise, so the rotation R drops out). The position
    terms are the same B B^T structure as the 2D filter. Bias random walks
    add q^2 dt.
    """
    Q = np.zeros((N_ERR, N_ERR))
    sa2, sg2 = cfg.accel_noise_std**2, cfg.gyro_noise_std**2
    Q[P_, P_] = _I3 * sa2 * dt**4 / 4
    Q[P_, V_] = Q[V_, P_] = _I3 * sa2 * dt**3 / 2
    Q[V_, V_] = _I3 * sa2 * dt**2
    Q[TH, TH] = _I3 * sg2 * dt**2
    Q[BA, BA] = _I3 * cfg.accel_bias_rw_std**2 * dt
    Q[BG, BG] = _I3 * cfg.gyro_bias_rw_std**2 * dt
    return Q


def eskf_predict(x: NominalState, P: FloatArray, f0: FloatArray, w0: FloatArray, f1: FloatArray,
                 w1: FloatArray, dt: float, cfg: FilterConfig3D) -> tuple[NominalState, FloatArray]:
    """Propagate nominal state (nonlinear) and error covariance (linear) by dt."""
    p, v, q, ba, bg = x
    f0c, f1c, w0c, w1c = f0 - ba, f1 - ba, w0 - bg, w1 - bg
    p1, v1, q1 = strapdown_step(p, v, q, f0c, w0c, f1c, w1c, dt)
    F = error_transition(q, q1, f0c, f1c, 0.5 * (w0c + w1c), dt)
    P1 = F @ P @ F.T + process_noise(cfg, dt)
    return (p1, v1, q1, ba, bg), 0.5 * (P1 + P1.T)


def inject(x: NominalState, dx: FloatArray) -> NominalState:
    """Fold an error estimate into the nominal state (q ← q ⊗ Exp(dtheta))."""
    p, v, q, ba, bg = x
    return (p + dx[P_], v + dx[V_], quat_normalize(quat_multiply(q, quat_exp(dx[TH]))),
            ba + dx[BA], bg + dx[BG])


def reset_jacobian(dtheta: FloatArray) -> FloatArray:
    """G = d(new error)/d(old error) after injecting ``dtheta``.

    After injection the attitude error is re-defined around the corrected
    orientation; to first order ``dtheta_new = (I - [dtheta/2]x) dtheta_old``.
    All other blocks are identity. Negligible for small corrections, but
    keeps P consistent after large ones.
    """
    G = np.eye(N_ERR)
    G[TH, TH] = _I3 - skew(0.5 * dtheta)
    return G


def eskf_update(x: NominalState, P: FloatArray, z: FloatArray,
                R: FloatArray) -> tuple[NominalState, FloatArray, FloatArray, FloatArray, float]:
    """Position-fix correction. Returns (x, P, innovation, S, NIS).

    ``H = [I 0 0 0 0]``, so ``H P = P[0:3, :]`` and ``S = P[0:3, 0:3] + R``.
    Gain by linear solve, covariance by the Joseph form, then injection and
    reset. NIS ``= y^T S^-1 y`` is chi^2 with 3 DOF (mean 3) when honest.
    """
    y = z - x[0]
    S = P[P_, P_] + R
    S = 0.5 * (S + S.T)
    K = np.linalg.solve(S, P[P_, :]).T
    dx = K @ y
    IKH = np.eye(N_ERR)
    IKH[:, P_] -= K
    P1 = IKH @ P @ IKH.T + K @ R @ K.T
    G = reset_jacobian(dx[TH])
    P1 = G @ P1 @ G.T
    nis = float(y @ np.linalg.solve(S, y))
    return inject(x, dx), 0.5 * (P1 + P1.T), y, S, nis


def initial_covariance(inputs: EstimatorInputs3D, cfg: FilterConfig3D) -> FloatArray:
    ini = inputs.initial
    d = np.concatenate([
        np.full(3, ini.position_std**2), np.full(3, ini.velocity_std**2), np.full(3, ini.attitude_std**2),
        np.full(3, cfg.accel_bias_initial_std**2), np.full(3, cfg.gyro_bias_initial_std**2),
    ])
    return np.diag(d)


def measurement_noise3(cfg: FilterConfig3D) -> FloatArray:
    return np.diag([cfg.horizontal_std**2, cfg.horizontal_std**2, cfg.vertical_std**2])


def run_eskf(inputs: EstimatorInputs3D, cfg: FilterConfig3D, label: str = "ESKF") -> EskfHistory3D:
    """Replay the IMU and position-fix streams through the ESKF.

    At each IMU time ``t_k`` (k > 0): predict from ``t_{k-1}`` using the
    samples at both ends, then update if a fix exists at exactly ``t_k``. A
    fix at ``t_0`` is applied before any prediction. Initial bias estimates
    are zero; the initial covariance comes from the declared initial stds.
    """
    imu, ini = inputs.imu, inputs.initial
    n = imu.t_ns.size
    fix_at = np.full(n, -1, dtype=np.int64)
    if len(inputs.fixes):
        idx = np.searchsorted(imu.t_ns, inputs.fixes.t_ns)
        if np.any(idx >= n) or np.any(imu.t_ns[np.minimum(idx, n - 1)] != inputs.fixes.t_ns):
            raise ValueError("position fix timestamps must lie on the IMU grid")
        fix_at[idx] = np.arange(len(inputs.fixes))
    R = measurement_noise3(cfg)

    out = {k: np.empty((n, 3)) for k in ("p", "v", "ba", "bg")}
    out_q = np.empty((n, 4))
    out_P = np.empty((n, N_ERR, N_ERR))
    updated = np.zeros(n, dtype=bool)
    innov = np.full((n, 3), np.nan)
    S_hist = np.full((n, 3, 3), np.nan)
    nis = np.full(n, np.nan)

    x: NominalState = (ini.position.copy(), ini.velocity.copy(), ini.orientation.copy(), np.zeros(3), np.zeros(3))
    P = initial_covariance(inputs, cfg)
    dts = np.diff(imu.t_ns) / 1e9
    for k in range(n):
        if k > 0:
            x, P = eskf_predict(x, P, imu.accel[k - 1], imu.gyro[k - 1], imu.accel[k], imu.gyro[k], dts[k - 1], cfg)
        j = fix_at[k]
        if j >= 0:
            x, P, innov[k], S_hist[k], nis[k] = eskf_update(x, P, inputs.fixes.position[j], R)
            updated[k] = True
        out["p"][k], out["v"][k], out_q[k], out["ba"][k], out["bg"][k] = x
        out_P[k] = P
    return EskfHistory3D(label=label, t_ns=imu.t_ns.copy(), position=out["p"], velocity=out["v"],
                         orientation=out_q, accel_bias=out["ba"], gyro_bias=out["bg"], P=out_P,
                         updated=updated, innovation=innov, S=S_hist, nis=nis)
