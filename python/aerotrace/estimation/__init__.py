"""Estimation layer: dead reckoning (B0), the linear Kalman filter (B1), and
the bias-estimating Kalman filter.

Estimators accept only ``EstimatorInputs`` and a ``FilterConfig``; they never
receive ground truth. Nothing here depends on evaluation or visualization.
"""

from aerotrace.estimation.dead_reckoning import run_dead_reckoning
from aerotrace.estimation.kalman_bias_2d import run_bias_kalman_filter
from aerotrace.estimation.kalman_2d import (
    H,
    UpdateResult,
    measurement_noise,
    predict,
    process_noise,
    run_filter,
    run_gated_kalman_filter,
    run_huber_kalman_filter,
    run_kalman_filter,
    run_recovery_kalman_filter,
    transition_matrices,
    update,
)

__all__ = [
    "H",
    "UpdateResult",
    "measurement_noise",
    "predict",
    "process_noise",
    "run_bias_kalman_filter",
    "run_dead_reckoning",
    "run_filter",
    "run_gated_kalman_filter",
    "run_huber_kalman_filter",
    "run_kalman_filter",
    "run_recovery_kalman_filter",
    "transition_matrices",
    "update",
]
