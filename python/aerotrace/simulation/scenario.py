"""Build a complete, reproducible simulation scenario from a config.

Random-number policy
--------------------
One master seed (``config.seed``) is expanded with ``numpy.random.SeedSequence``
into independent child streams, one per noise source, in a **fixed order**:

    0: accelerometer noise
    1: position-fix noise
    2: initial-estimate error
    3: accelerometer-bias random walk
    4: position-fix outliers
    5: stress-test perturbations (see ``stress.py``; unused by build_scenario)

``SeedSequence.spawn`` produces statistically independent streams, so e.g.
changing the accelerometer noise level does not change the position-fix noise
draws. Do not reorder these; add new noise sources at the end.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from aerotrace.config import ScenarioConfig
from aerotrace.simulation.initialization import sample_initial_estimate
from aerotrace.simulation.outages import apply_outages
from aerotrace.simulation.sensors import (
    inject_outliers,
    simulate_accelerometer,
    simulate_bias,
    simulate_position_fixes,
)
from aerotrace.simulation.trajectory import AnalyticTrajectory, make_time_grid
from aerotrace.types import EstimatorInputs, Scenario

_STREAM_ORDER = ("imu", "position_fix", "initial", "bias_walk", "outliers", "stress")


def make_rngs(seed: int) -> dict[str, np.random.Generator]:
    """Independent named generators derived from one master seed."""
    children = np.random.SeedSequence(seed).spawn(len(_STREAM_ORDER))
    return {name: np.random.default_rng(ss) for name, ss in zip(_STREAM_ORDER, children)}


def build_scenario(config: ScenarioConfig) -> Scenario:
    """Generate ground truth, sensor streams, outages and initial estimate."""
    rngs = make_rngs(config.seed)
    timing = config.timing

    t_ns = make_time_grid(timing.num_imu_samples, timing.imu_dt_ns)
    truth = AnalyticTrajectory(config.trajectory).sample(t_ns)

    bias = simulate_bias(t_ns, config.imu.bias, config.imu.bias_rw_std, rngs["bias_walk"])
    truth = dataclasses.replace(truth, accel_bias=bias)  # recorded for evaluation only
    imu = simulate_accelerometer(
        truth,
        config.imu.noise_std,
        config.imu.bias if config.imu.bias_rw_std == 0.0 else bias,
        rngs["imu"],
    )
    all_fixes = simulate_position_fixes(
        truth, timing.fix_decimation, config.position_fix.noise_std, rngs["position_fix"]
    )
    all_fixes, is_outlier = inject_outliers(
        all_fixes, config.position_fix.outlier_prob, config.position_fix.outlier_std, rngs["outliers"]
    )
    fixes, available = apply_outages(all_fixes, config.outages_s)
    initial = sample_initial_estimate(
        truth, config.initial.position_std, config.initial.velocity_std, rngs["initial"]
    )

    return Scenario(
        truth=truth,
        inputs=EstimatorInputs(imu=imu, fixes=fixes, initial=initial),
        all_fixes=all_fixes,
        fix_available=available,
        outage_windows_s=config.outages_s,
        seed=config.seed,
        fix_is_outlier=is_outlier,
    )
