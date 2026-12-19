"""Simulated initial state estimate.

A real system starts with *some* estimate of where it is and how fast it is
moving (e.g. from a startup position fix and an assumption of rest), along
with a statement of how uncertain that estimate is.

Here we simulate that by drawing the initial estimate once from

    x0_hat ~ N(x_true(0), P0),   P0 = diag(sp^2, sp^2, sv^2, sv^2)

and handing the estimator ``(x0_hat, P0)``. This is a *simulated independent
initialization*: the true initial state is used only to generate the noisy
draw, exactly as it is used to generate noisy measurements, and the estimator
never sees ``x_true(0)`` itself. Because the draw is consistent with ``P0``,
the filter's initial covariance is honest by construction.

All estimators in a comparison receive the same ``(x0_hat, P0)``.
"""

from __future__ import annotations

import numpy as np

from aerotrace.types import GroundTruth, InitialEstimate


def initial_covariance(position_std: float, velocity_std: float) -> np.ndarray:
    """Diagonal P0 for state ordering [px, py, vx, vy]."""
    return np.diag([position_std**2, position_std**2, velocity_std**2, velocity_std**2])


def sample_initial_estimate(
    truth: GroundTruth,
    position_std: float,
    velocity_std: float,
    rng: np.random.Generator,
) -> InitialEstimate:
    """Draw a noisy initial state estimate consistent with its covariance."""
    x_true0 = np.concatenate([truth.position[0], truth.velocity[0]])
    stds = np.array([position_std, position_std, velocity_std, velocity_std])
    x0_hat = x_true0 + rng.normal(0.0, 1.0, size=4) * stds
    return InitialEstimate(x0=x0_hat, P0=initial_covariance(position_std, velocity_std))
