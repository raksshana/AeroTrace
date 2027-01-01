"""Build a complete, reproducible 3D scenario from a config.

Random-number policy (same idea as 2D, independent list): one master seed
is expanded with ``SeedSequence.spawn`` into named streams in a **fixed
order**. Do not reorder; append new sources at the end.

    0: accelerometer noise       3: initial-estimate error        6: position-fix outliers
    1: gyroscope noise           4: accelerometer-bias random walk 7: stress perturbations
    2: position-fix noise        5: gyroscope-bias random walk       (``stress3d.py``)
    8: landmark placement        9: pixel noise                   10: feature-track loss
    11: right-camera pixel noise (stereo)
                                                                      (8-11: ``camera3d.py``)
"""

from __future__ import annotations

import dataclasses

import numpy as np

from aerotrace.config3d import Scenario3DConfig
from aerotrace.geometry import quat_exp, quat_multiply
from aerotrace.simulation.outages import outage_mask
from aerotrace.simulation.sensors3d import (
    inject_outliers3,
    simulate_bias3,
    simulate_imu,
    simulate_position_fixes3,
)
from aerotrace.simulation.trajectory import make_time_grid
from aerotrace.simulation.trajectory3d import AnalyticTrajectory3D
from aerotrace.types3d import (
    EstimatorInputs3D,
    GroundTruth3D,
    InitialEstimate3D,
    PositionFixStream3D,
    Scenario3D,
)

STREAM_ORDER_3D = ("accel", "gyro", "position_fix", "initial", "accel_bias_walk", "gyro_bias_walk",
                   "outliers", "stress", "landmarks", "pixel_noise", "track_loss",
                   "pixel_noise_right")


def make_rngs3d(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(STREAM_ORDER_3D))
    return {name: np.random.default_rng(ss) for name, ss in zip(STREAM_ORDER_3D, children)}


def sample_initial_estimate3d(truth: GroundTruth3D, position_std: float, velocity_std: float,
                              attitude_std: float, rng: np.random.Generator) -> InitialEstimate3D:
    """Noisy initial estimate, consistent with the declared stds.

    Attitude: draw a body-frame error ``dtheta ~ N(0, attitude_std^2 I)`` and
    set ``q_est = q_true ⊗ Exp(-dtheta)``, so that
    ``q_true = q_est ⊗ Exp(dtheta)`` (the filter's error definition).
    """
    z = rng.normal(0.0, 1.0, size=9)
    dtheta = z[6:9] * attitude_std
    return InitialEstimate3D(
        position=truth.position[0] + z[0:3] * position_std,
        velocity=truth.velocity[0] + z[3:6] * velocity_std,
        orientation=quat_multiply(truth.orientation[0], quat_exp(-dtheta)),
        position_std=position_std, velocity_std=velocity_std, attitude_std=attitude_std,
    )


def build_scenario3d(config: Scenario3DConfig) -> Scenario3D:
    """Generate 3D ground truth, IMU, position fixes, outages and initial estimate."""
    rngs = make_rngs3d(config.seed)
    timing = config.timing
    t_ns = make_time_grid(timing.num_imu_samples, timing.imu_dt_ns)
    truth = AnalyticTrajectory3D(config.trajectory).sample(t_ns)

    imu_c = config.imu
    ba = simulate_bias3(t_ns, imu_c.accel_bias, imu_c.accel_bias_rw_std, rngs["accel_bias_walk"])
    bg = simulate_bias3(t_ns, imu_c.gyro_bias, imu_c.gyro_bias_rw_std, rngs["gyro_bias_walk"])
    truth = dataclasses.replace(truth, accel_bias=ba, gyro_bias=bg)  # evaluation only
    imu = simulate_imu(truth, imu_c.accel_noise_std, imu_c.gyro_noise_std, ba, bg, rngs["accel"], rngs["gyro"])

    fix_c = config.position_fix
    all_fixes = simulate_position_fixes3(truth, timing.fix_decimation, fix_c.horizontal_std,
                                         fix_c.vertical_std, rngs["position_fix"])
    all_fixes, is_outlier = inject_outliers3(all_fixes, fix_c.outlier_prob, fix_c.outlier_std, rngs["outliers"])
    available = ~outage_mask(all_fixes.t_ns, config.outages_s)
    available.setflags(write=False)
    fixes = PositionFixStream3D(all_fixes.t_ns[available].copy(), all_fixes.position[available].copy())

    ini = config.initial
    initial = sample_initial_estimate3d(truth, ini.position_std, ini.velocity_std, ini.attitude_std,
                                        rngs["initial"])
    return Scenario3D(
        truth=truth,
        inputs=EstimatorInputs3D(imu=imu, fixes=fixes, initial=initial),
        all_fixes=all_fixes,
        fix_available=available,
        outage_windows_s=config.outages_s,
        seed=config.seed,
        fix_is_outlier=is_outlier,
    )
