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
from aerotrace.estimation.linear_kf import chi2_3dof_quantile
from aerotrace.estimation.strapdown import strapdown_step
from aerotrace.geometry.fast import qexp, qmul, qnormalize, rotmat, skew3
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
    R0, R1 = rotmat(q0), rotmat(q1)
    Phi = rotmat(qexp(w_mid * dt)).T  # d(dtheta1)/d(dtheta0)
    Jr_dt = (_I3 - 0.5 * skew3(w_mid * dt)) * dt  # -d(dtheta1)/d(db_g)
    A0, A1 = R0 @ skew3(f0), R1 @ skew3(f1)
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
                 w1: FloatArray, dt: float, cfg: FilterConfig3D,
                 Q: FloatArray | None = None) -> tuple[NominalState, FloatArray]:
    """Propagate nominal state (nonlinear) and error covariance (linear) by dt.

    ``Q`` may be passed in pre-computed (it depends only on cfg and dt).
    """
    p, v, q, ba, bg = x
    f0c, f1c, w0c, w1c = f0 - ba, f1 - ba, w0 - bg, w1 - bg
    p1, v1, q1 = strapdown_step(p, v, q, f0c, w0c, f1c, w1c, dt)
    F = error_transition(q, q1, f0c, f1c, 0.5 * (w0c + w1c), dt)
    P1 = F @ P @ F.T + (process_noise(cfg, dt) if Q is None else Q)
    return (p1, v1, q1, ba, bg), 0.5 * (P1 + P1.T)


def inject(x: NominalState, dx: FloatArray) -> NominalState:
    """Fold an error estimate into the nominal state (q ← q ⊗ Exp(dtheta))."""
    p, v, q, ba, bg = x
    return (p + dx[P_], v + dx[V_], qnormalize(qmul(q, qexp(dx[TH]))),
            ba + dx[BA], bg + dx[BG])


def reset_jacobian(dtheta: FloatArray) -> FloatArray:
    """G = d(new error)/d(old error) after injecting ``dtheta``.

    After injection the attitude error is re-defined around the corrected
    orientation; to first order ``dtheta_new = (I - [dtheta/2]x) dtheta_old``.
    All other blocks are identity. Negligible for small corrections, but
    keeps P consistent after large ones.
    """
    G = np.eye(N_ERR)
    G[TH, TH] = _I3 - skew3(0.5 * dtheta)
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


def innovation3(x: NominalState, P: FloatArray, z: FloatArray, R: FloatArray) -> tuple[FloatArray, FloatArray, float]:
    """Innovation, its covariance and NIS for a position fix, without updating."""
    y = z - x[0]
    S = P[P_, P_] + R
    S = 0.5 * (S + S.T)
    return y, S, float(y @ np.linalg.solve(S, y))


RECOVERY_MODES = ("suspend", "reset_pv", "reset_full")


def run_eskf(inputs: EstimatorInputs3D, cfg: FilterConfig3D, label: str = "ESKF", gate: bool = False,
             recovery_after: int | None = None, recovery_mode: str = "suspend",
             huber_k: float | None = None) -> EskfHistory3D:
    """Replay the IMU and position-fix streams through the ESKF.

    At each IMU time ``t_k`` (k > 0): predict from ``t_{k-1}`` using the
    samples at both ends, then update if a fix exists at exactly ``t_k``. A
    fix at ``t_0`` is applied before any prediction. Initial bias estimates
    come from ``inputs.initial`` (zero if not given); the initial covariance comes from the declared initial stds.

    Robustness options (off by default; same logic as the 2D filter):

    * ``gate``: reject a fix when ``NIS > chi2_3(innovation_gate_prob)``
      (16.27 at 0.999); a rejected fix is treated exactly like a missing one.
    * ``recovery_after = N`` (needs ``gate``): when N consecutive fixes fail
      the gate, assume the *filter* has drifted rather than the fixes.
      ``recovery_mode`` selects what happens then:

      - ``"suspend"`` (default): stop gating. Apply fixes like the plain
        filter until one passes the gate on its own, then resume gating. P
        is not modified. Every fix applied while suspended is flagged in
        ``recovered``.
      - ``"reset_pv"``: reset the position/velocity blocks of P to their
        start-up values (cross-covariances zeroed), then apply the fix.
      - ``"reset_full"``: reset all of P to its start-up value, then apply.

      The reset modes were measured to *worsen* lockout in 3D (see
      ``docs/estimation_math.md`` §17); they are kept for that comparison.

    * ``huber_k`` (no gate): soft down-weighting instead of a yes/no gate.
      With ``d = sqrt(NIS)`` of the fix, it is applied with weight
      ``w = min(1, huber_k / d)``, i.e. with noise ``R / w``. Ordinary fixes
      are used normally; a surprising one still counts, but its pull on the
      state is capped. Nothing is ever rejected, so there is nothing to lock
      out. The recorded NIS uses the nominal ``S`` (before re-weighting).
    """
    if recovery_after is not None and (not gate or recovery_after < 1):
        raise ValueError("recovery_after must be >= 1 and requires gate=True")
    if recovery_mode not in RECOVERY_MODES:
        raise ValueError(f"recovery_mode must be one of {RECOVERY_MODES}")
    if huber_k is not None and (gate or not huber_k > 0.0):
        raise ValueError("huber_k must be > 0 and cannot be combined with a gate")
    imu, ini = inputs.imu, inputs.initial
    n = imu.t_ns.size
    fix_at = np.full(n, -1, dtype=np.int64)
    if len(inputs.fixes):
        idx = np.searchsorted(imu.t_ns, inputs.fixes.t_ns)
        if np.any(idx >= n) or np.any(imu.t_ns[np.minimum(idx, n - 1)] != inputs.fixes.t_ns):
            raise ValueError("position fix timestamps must lie on the IMU grid")
        fix_at[idx] = np.arange(len(inputs.fixes))
    R = measurement_noise3(cfg)
    threshold = chi2_3dof_quantile(cfg.innovation_gate_prob) if gate else None

    out = {k: np.empty((n, 3)) for k in ("p", "v", "ba", "bg")}
    out_q = np.empty((n, 4))
    out_P = np.empty((n, N_ERR, N_ERR))
    updated = np.zeros(n, dtype=bool)
    rejected = np.zeros(n, dtype=bool)
    recovered = np.zeros(n, dtype=bool)
    innov = np.full((n, 3), np.nan)
    S_hist = np.full((n, 3, 3), np.nan)
    nis = np.full(n, np.nan)
    weight = np.full(n, np.nan)

    ba0 = np.zeros(3) if ini.accel_bias is None else ini.accel_bias.copy()
    bg0 = np.zeros(3) if ini.gyro_bias is None else ini.gyro_bias.copy()
    x: NominalState = (ini.position.copy(), ini.velocity.copy(), ini.orientation.copy(), ba0, bg0)
    P = initial_covariance(inputs, cfg)
    P0_full = P.copy()
    P_pv0 = P[0:6, 0:6].copy()
    suspended = False
    dts = np.diff(imu.t_ns) / 1e9
    q_cache: dict[float, FloatArray] = {}
    streak = 0
    for k in range(n):
        if k > 0:
            dt = dts[k - 1]
            Q = q_cache.get(dt)
            if Q is None:
                Q = q_cache[dt] = process_noise(cfg, dt)
            x, P = eskf_predict(x, P, imu.accel[k - 1], imu.gyro[k - 1], imu.accel[k], imu.gyro[k], dt, cfg, Q)
        j = fix_at[k]
        if j >= 0:
            z = inputs.fixes.position[j]
            apply = True
            w = 1.0
            if huber_k is not None:
                _, _, d2 = innovation3(x, P, z, R)
                d = float(np.sqrt(d2))
                w = 1.0 if d <= huber_k else huber_k / d
            if threshold is not None:
                y, S, d2 = innovation3(x, P, z, R)
                if suspended and d2 <= threshold:
                    suspended = False  # fixes agree with the filter again: resume gating
                if suspended:
                    recovered[k] = True  # applied although it fails the gate
                elif d2 > threshold:
                    streak += 1
                    if recovery_after is not None and streak >= recovery_after:
                        if recovery_mode == "suspend":
                            suspended = True
                        elif recovery_mode == "reset_pv":
                            P = P.copy()
                            P[0:6, :] = 0.0
                            P[:, 0:6] = 0.0
                            P[0:6, 0:6] = P_pv0
                        else:
                            P = P0_full.copy()
                        recovered[k] = True
                        streak = 0
                    else:
                        apply = False
                        rejected[k] = True
                        innov[k], S_hist[k], nis[k] = y, S, d2
                else:
                    streak = 0
            if apply:
                x, P, innov[k], S_hist[k], nis_k = eskf_update(x, P, z, R if w == 1.0 else R / w)
                if huber_k is not None:
                    S_hist[k] = S_hist[k] - R / w + R  # report the nominal S, matching the NIS
                    nis_k = d2
                nis[k] = d2 if recovered[k] else nis_k  # for a recovery, keep the NIS that failed
                updated[k] = True
            weight[k] = w if apply else 0.0
        out["p"][k], out["v"][k], out_q[k], out["ba"][k], out["bg"][k] = x
        out_P[k] = P
    return EskfHistory3D(label=label, t_ns=imu.t_ns.copy(), position=out["p"], velocity=out["v"],
                         orientation=out_q, accel_bias=out["ba"], gyro_bias=out["bg"], P=out_P,
                         updated=updated, innovation=innov, S=S_hist, nis=nis,
                         rejected=rejected, recovered=recovered, weight=weight)


def run_gated_eskf(inputs: EstimatorInputs3D, cfg: FilterConfig3D) -> EskfHistory3D:
    """ESKF with a chi^2_3 innovation gate on position fixes."""
    return run_eskf(inputs, cfg, label="Gated ESKF", gate=True)


def run_recovery_eskf(inputs: EstimatorInputs3D, cfg: FilterConfig3D, recovery_after: int | None = None,
                      mode: str = "suspend") -> EskfHistory3D:
    """Gated ESKF with lockout recovery after N consecutive rejections."""
    n = cfg.gate_recovery_after if recovery_after is None else recovery_after
    names = {"suspend": "suspend gate", "reset_pv": "reset pos/vel P", "reset_full": "reset full P"}
    return run_eskf(inputs, cfg, label=f"Gated ESKF + recovery (N={n}, {names[mode]})", gate=True,
                    recovery_after=n, recovery_mode=mode)


def run_huber_eskf(inputs: EstimatorInputs3D, cfg: FilterConfig3D) -> EskfHistory3D:
    """ESKF with Huber down-weighting of position fixes (no gate).

    ``k = sqrt(chi2_3(cfg.huber_prob))`` (2.80 at 0.95): fixes up to that
    many sigmas are used normally; beyond, weight ``k / sqrt(NIS)``.
    """
    return run_eskf(inputs, cfg, label="Huber ESKF", huber_k=float(np.sqrt(chi2_3dof_quantile(cfg.huber_prob))))
