"""B0 baseline: inertial dead reckoning (no position corrections).

Dead reckoning integrates the accelerometer twice, starting from the same
initial estimate as the Kalman filter, and never looks at a position fix.

It reuses the Kalman filter's *prediction* step on purpose: that way the only
difference between B0 and B1 is the presence of corrections, so any gap in
their performance is attributable to the corrections and nothing else.

Because the prediction step also propagates covariance, dead reckoning
reports an honest, ever-growing uncertainty ``P``. With no corrections,
position uncertainty grows without bound - roughly like ``t^3`` in variance
from accelerometer noise, plus ``t^2`` from initial velocity error.
"""

from __future__ import annotations

from aerotrace.config import FilterConfig
from aerotrace.estimation.kalman_2d import run_filter
from aerotrace.types import EstimateHistory, EstimatorInputs


def run_dead_reckoning(inputs: EstimatorInputs, params: FilterConfig) -> EstimateHistory:
    """Integrate IMU samples from the initial estimate, ignoring all fixes.

    Accepts only :class:`EstimatorInputs` - it has no access to ground truth.
    ``params.position_noise_std`` is unused (no measurements are applied).
    """
    return run_filter(inputs.imu, None, inputs.initial, params, label="Dead reckoning")
