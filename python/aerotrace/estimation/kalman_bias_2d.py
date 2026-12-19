"""Bias-estimating 2D Kalman filter: position, velocity and accelerometer bias.

The plain filter (``kalman_2d``) assumes the accelerometer error is zero-mean
white noise. Real accelerometers also have a slowly varying **bias**. This
variant adds the bias to the state and estimates it online::

    x = [px, py, vx, vy, bx, by]^T      (m, m, m/s, m/s, m/s^2, m/s^2)
    u = a_true + b + w                  measured acceleration (m/s^2)

so the true acceleration is ``a = u - b - w``. Holding ``u`` and ``b`` constant
over a step of length dt (zero-order hold)::

    p+ = p + v dt + 1/2 (u - b) dt^2
    v+ = v + (u - b) dt
    b+ = b + (random walk)

In matrix form ``x+ = F x + B u`` with::

    F = [[I, dt I, -dt^2/2 I],        B = [[dt^2/2 I],
         [0,    I,     -dt I],             [dt     I],
         [0,    0,         I]]             [0       ]]

(each block is 2x2). The ``-dt^2/2`` and ``-dt`` blocks are how the filter
*subtracts its current bias estimate* from every accelerometer reading.

Process noise has two independent parts (derivations in
``docs/estimation_math.md`` section 11):

* white accelerometer noise, exactly as before:  ``sigma_a^2 B B^T``
* bias random walk with intensity ``q = bias_rw_std^2`` (continuous-time),
  integrated exactly through the dynamics::

      q * [[ dt^5/20,  dt^4/8, -dt^3/6],
           [ dt^4/8,   dt^3/3, -dt^2/2],
           [-dt^3/6,  -dt^2/2,  dt    ]]     (per axis, blocks p, v, b)

  The negative signs come from ``v' = u - b``: a larger bias makes the
  filter's velocity and position smaller.

Why can position fixes reveal the bias at all? Because a constant bias makes
the prediction drift in a *consistent* direction (like 1/2 b t^2). The
observability matrix ``[H; HF; HF^2]`` of this model has full rank 6, so
repeated position fixes determine position, velocity and bias. The
filter learns the bias while fixes are available and keeps subtracting its
estimate during an outage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from aerotrace.config import FilterConfig
from aerotrace.estimation.kalman_2d import measurement_noise
from aerotrace.estimation.linear_kf import replay
from aerotrace.types import EstimateHistory, EstimatorInputs, FloatArray, InitialEstimate

STATE_DIM = 6
LABEL = "Bias-estimating KF"

H: FloatArray = np.hstack([np.eye(2), np.zeros((2, 4))])
H.setflags(write=False)


def bias_transition_matrices(dt: float) -> tuple[FloatArray, FloatArray]:
    """F (6x6) and B (6x2) for the [p, v, b] model; see module docstring."""
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    I2 = np.eye(2)
    Z2 = np.zeros((2, 2))
    F = np.block([
        [I2, dt * I2, -0.5 * dt**2 * I2],
        [Z2, I2, -dt * I2],
        [Z2, Z2, I2],
    ])
    B = np.vstack([0.5 * dt**2 * I2, dt * I2, Z2])
    return F, B


def bias_process_noise(dt: float, accel_std: float, bias_rw_std: float) -> FloatArray:
    """Q (6x6): white accelerometer noise plus an exactly-discretized bias random walk."""
    if not (np.isfinite(accel_std) and accel_std >= 0.0):
        raise ValueError(f"accel_std must be finite and >= 0, got {accel_std}")
    if not (np.isfinite(bias_rw_std) and bias_rw_std >= 0.0):
        raise ValueError(f"bias_rw_std must be finite and >= 0, got {bias_rw_std}")
    _, B = bias_transition_matrices(dt)
    Q = accel_std**2 * (B @ B.T)
    q = bias_rw_std**2
    if q > 0.0:
        per_axis = q * np.array([
            [dt**5 / 20, dt**4 / 8, -dt**3 / 6],
            [dt**4 / 8, dt**3 / 3, -dt**2 / 2],
            [-dt**3 / 6, -dt**2 / 2, dt],
        ])
        Q += np.kron(per_axis, np.eye(2))  # expand to blocks (p, v, b) x (x, y)
    return Q


@dataclass(frozen=True)
class BiasAugmentedModel:
    """[p, v, b] model; implements ``linear_kf.MotionModel``."""

    accel_std: float
    bias_rw_std: float
    state_dim: ClassVar[int] = STATE_DIM
    H: ClassVar[FloatArray] = H

    def matrices(self, dt: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        F, B = bias_transition_matrices(dt)
        return F, B, bias_process_noise(dt, self.accel_std, self.bias_rw_std)


def augment_initial(initial: InitialEstimate, bias_initial_std: float) -> tuple[FloatArray, FloatArray]:
    """Extend a [p, v] initial estimate with an unknown bias: estimate 0, std ``bias_initial_std``.

    The bias guess is 0 because nothing is known about it at start-up; the
    prior std says how large it plausibly is (e.g. from a datasheet). The
    true bias is never used here.
    """
    x0 = np.concatenate([initial.x0, np.zeros(2)])
    P0 = np.zeros((STATE_DIM, STATE_DIM))
    P0[:4, :4] = initial.P0
    P0[4:, 4:] = bias_initial_std**2 * np.eye(2)
    return x0, P0


def run_bias_kalman_filter(inputs: EstimatorInputs, params: FilterConfig) -> EstimateHistory:
    """Bias-estimating filter: IMU prediction with bias subtraction, plus fix correction.

    Accepts only :class:`EstimatorInputs` - it has no access to ground truth,
    and in particular not to the simulated bias.
    """
    accel_std = float(np.hypot(params.accel_noise_std, params.model_accel_std))
    x0, P0 = augment_initial(inputs.initial, params.bias_initial_std)
    return replay(
        inputs.imu, inputs.fixes, x0, P0,
        BiasAugmentedModel(accel_std, params.bias_rw_std),
        measurement_noise(params.position_noise_std), LABEL,
    )
