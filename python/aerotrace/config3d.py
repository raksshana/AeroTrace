"""3D scenario configuration: YAML -> validated, immutable dataclasses.

Same rules as the 2D ``config.py``: every number that affects a run is in
the file, and unknown keys are rejected.

Noise assumptions (they define the experiment):

* **Accelerometer** (body frame, measures specific force): white Gaussian
  noise, independent per axis and per sample, std ``imu.accel_noise_std``
  (m/s^2). Bias: initial ``imu.accel_bias`` (m/s^2), optionally a random
  walk with intensity ``imu.accel_bias_rw_std`` (m/s^2/sqrt(s)).
* **Gyroscope** (body frame, measures angular rate): white Gaussian noise,
  std ``imu.gyro_noise_std`` (rad/s), and bias ``imu.gyro_bias`` (rad/s)
  with optional random walk ``imu.gyro_bias_rw_std`` (rad/s/sqrt(s)).
* Datasheets (and the EuRoC dataset's ``sensor.yaml``) give noise
  *densities*; per-sample std = density * sqrt(sample rate). The default
  config uses the EuRoC ADIS16448 values as listed in its ``sensor.yaml``
  (gyro 1.6968e-4 rad/s/sqrt(Hz), accel 2.0e-3 m/s^2/sqrt(Hz), at 200 Hz);
  verify against the files when the dataset is loaded.
* **Position fixes** (world frame): white Gaussian noise, std
  ``position_fix.horizontal_std`` on x and y and ``position_fix.vertical_std``
  on z (m). GNSS vertical error is typically larger than horizontal; the
  ratio is an assumption.
* **Initial estimate**: position and velocity errors Gaussian per axis
  (``initial.position_std``, ``initial.velocity_std``); attitude error a
  Gaussian body-frame rotation vector with per-axis std
  ``initial.attitude_std`` (rad).
* IMU samples are *instantaneous* values at the sample time (not averages
  over the interval). Estimators that hold a sample constant over the next
  interval therefore make a small discretization error; see
  ``docs/estimation_math.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from aerotrace.config import (
    ConfigError,
    TimingConfig,
    _count,
    _gate_prob,
    _nonneg,
    _parse_outages,
    _parse_timing,
    _positive,
    _take,
)

_AXES_3D = ("x", "y", "z")
_ANGLES = ("roll", "pitch", "yaw")


def _vec3(value: Any, name: str) -> tuple[float, float, float]:
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"'{name}' must be a list of three numbers") from exc
    return (x, y, z)


@dataclass(frozen=True)
class Sinusoid3D:
    """``amplitude * sin(2*pi*t/period_s + phase_rad)`` on one position axis (m)."""

    axis: str
    amplitude_m: float
    period_s: float
    phase_rad: float = 0.0


@dataclass(frozen=True)
class AngleSinusoid:
    """``amplitude_rad * sin(2*pi*t/period_s + phase_rad)``."""

    amplitude_rad: float
    period_s: float
    phase_rad: float = 0.0


@dataclass(frozen=True)
class AngleProfile:
    """``angle(t) = offset_rad + rate_rad_s * t + sum of sinusoids``."""

    offset_rad: float = 0.0
    rate_rad_s: float = 0.0
    components: tuple[AngleSinusoid, ...] = ()


@dataclass(frozen=True)
class Trajectory3DConfig:
    p0: tuple[float, float, float]
    v0: tuple[float, float, float]
    a0: tuple[float, float, float]
    components: tuple[Sinusoid3D, ...]
    roll: AngleProfile = AngleProfile()
    pitch: AngleProfile = AngleProfile()
    yaw: AngleProfile = AngleProfile()


@dataclass(frozen=True)
class Imu3DConfig:
    accel_noise_std: float  # m/s^2 per sample per axis
    gyro_noise_std: float  # rad/s per sample per axis
    accel_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m/s^2
    gyro_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rad/s
    accel_bias_rw_std: float = 0.0  # m/s^2/sqrt(s)
    gyro_bias_rw_std: float = 0.0  # rad/s/sqrt(s)


@dataclass(frozen=True)
class PositionFix3DConfig:
    horizontal_std: float  # m, x and y
    vertical_std: float  # m, z
    outlier_prob: float = 0.0  # probability a fix is an outlier
    outlier_std: float = 0.0  # m per axis, extra error of an outlier


@dataclass(frozen=True)
class Initial3DConfig:
    position_std: float  # m per axis
    velocity_std: float  # m/s per axis
    attitude_std: float  # rad per axis (body-frame rotation vector)


@dataclass(frozen=True)
class FilterConfig3D:
    """What the 3D error-state filter *assumes* (kept separate from the
    simulator's true settings, as in 2D). Equal values = matched filter.

    Attributes:
        accel_noise_std, gyro_noise_std: per-sample IMU white-noise std
            (m/s^2, rad/s) -> process noise.
        accel_bias_rw_std, gyro_bias_rw_std: bias random-walk intensities
            (m/s^2/sqrt(s), rad/s/sqrt(s)); 0 = constant bias.
        accel_bias_initial_std, gyro_bias_initial_std: prior std of each
            bias component (initial bias estimate is 0).
        horizontal_std, vertical_std: assumed position-fix noise (m) -> R.
        innovation_gate_prob: gated variants only. A fix is rejected when its
            NIS exceeds the chi^2_3 quantile at this probability (0.999 ->
            16.27), so an honest filter wrongly rejects 0.1 % of good fixes.
        gate_recovery_after: recovery variant only. After this many
            consecutive gate failures the filter assumes it has drifted and,
            in the default "suspend" mode, stops gating until a fix passes
            the gate again.
        huber_prob: Huber variant only. Fixes with NIS below the chi^2_3
            quantile at this probability (0.95 -> 7.81, k = 2.80) get full
            weight; beyond it the weight is ``k / sqrt(NIS)`` (noise ``R / w``).
    """

    accel_noise_std: float
    gyro_noise_std: float
    horizontal_std: float
    vertical_std: float
    accel_bias_rw_std: float = 0.0
    gyro_bias_rw_std: float = 0.0
    accel_bias_initial_std: float = 0.05
    gyro_bias_initial_std: float = 0.005
    innovation_gate_prob: float = 0.999
    gate_recovery_after: int = 5
    huber_prob: float = 0.95


@dataclass(frozen=True)
class Scenario3DConfig:
    seed: int
    timing: TimingConfig
    trajectory: Trajectory3DConfig
    imu: Imu3DConfig
    position_fix: PositionFix3DConfig
    initial: Initial3DConfig
    outages_s: tuple[tuple[float, float], ...] = field(default_factory=tuple)


def _parse_angle(d: Any, name: str) -> AngleProfile:
    d = _take(d or {}, {"offset_rad", "rate_rad_s", "components"}, name)
    comps = []
    for i, c in enumerate(d.get("components") or []):
        c = _take(c, {"amplitude_rad", "period_s", "phase_rad"}, f"{name}.components[{i}]")
        comps.append(AngleSinusoid(
            amplitude_rad=float(c["amplitude_rad"]),
            period_s=_positive(c["period_s"], f"{name}.components[{i}].period_s"),
            phase_rad=float(c.get("phase_rad", 0.0)),
        ))
    return AngleProfile(offset_rad=float(d.get("offset_rad", 0.0)),
                        rate_rad_s=float(d.get("rate_rad_s", 0.0)), components=tuple(comps))


def _parse_trajectory(d: Any) -> Trajectory3DConfig:
    d = _take(d, {"p0", "v0", "a0", "components"}, "trajectory")
    comps = []
    for i, c in enumerate(d.get("components") or []):
        c = _take(c, {"axis", "amplitude_m", "period_s", "phase_rad"}, f"trajectory.components[{i}]")
        axis = str(c["axis"])
        if axis not in _AXES_3D:
            raise ConfigError(f"trajectory.components[{i}].axis must be one of {_AXES_3D}")
        comps.append(Sinusoid3D(
            axis=axis, amplitude_m=float(c["amplitude_m"]),
            period_s=_positive(c["period_s"], f"trajectory.components[{i}].period_s"),
            phase_rad=float(c.get("phase_rad", 0.0)),
        ))
    zero = (0.0, 0.0, 0.0)
    return Trajectory3DConfig(
        p0=_vec3(d.get("p0", zero), "trajectory.p0"),
        v0=_vec3(d.get("v0", zero), "trajectory.v0"),
        a0=_vec3(d.get("a0", zero), "trajectory.a0"),
        components=tuple(comps),
    )


_ROOT = {"seed", "timing", "trajectory", "attitude", "imu", "position_fix", "initial", "outages_s", "filter"}


def config3d_from_dict(d: dict[str, Any]) -> Scenario3DConfig:
    """Build and validate a :class:`Scenario3DConfig` from a plain dict."""
    d = _take(d, _ROOT, "<root>")
    seed = d.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError("'seed' must be a non-negative integer")
    try:
        timing = _parse_timing(d["timing"])
        traj = _parse_trajectory(d["trajectory"])
        att = _take(d.get("attitude") or {}, set(_ANGLES), "attitude")
        traj = Trajectory3DConfig(
            p0=traj.p0, v0=traj.v0, a0=traj.a0, components=traj.components,
            roll=_parse_angle(att.get("roll"), "attitude.roll"),
            pitch=_parse_angle(att.get("pitch"), "attitude.pitch"),
            yaw=_parse_angle(att.get("yaw"), "attitude.yaw"),
        )
        imu_d = _take(d["imu"], {"accel_noise_std", "gyro_noise_std", "accel_bias", "gyro_bias",
                                 "accel_bias_rw_std", "gyro_bias_rw_std"}, "imu")
        imu = Imu3DConfig(
            accel_noise_std=_nonneg(imu_d["accel_noise_std"], "imu.accel_noise_std"),
            gyro_noise_std=_nonneg(imu_d["gyro_noise_std"], "imu.gyro_noise_std"),
            accel_bias=_vec3(imu_d.get("accel_bias", (0, 0, 0)), "imu.accel_bias"),
            gyro_bias=_vec3(imu_d.get("gyro_bias", (0, 0, 0)), "imu.gyro_bias"),
            accel_bias_rw_std=_nonneg(imu_d.get("accel_bias_rw_std", 0.0), "imu.accel_bias_rw_std"),
            gyro_bias_rw_std=_nonneg(imu_d.get("gyro_bias_rw_std", 0.0), "imu.gyro_bias_rw_std"),
        )
        fix_d = _take(d["position_fix"], {"horizontal_std", "vertical_std", "outlier_prob", "outlier_std"},
                      "position_fix")
        fix = PositionFix3DConfig(
            horizontal_std=_nonneg(fix_d["horizontal_std"], "position_fix.horizontal_std"),
            vertical_std=_nonneg(fix_d["vertical_std"], "position_fix.vertical_std"),
            outlier_prob=_nonneg(fix_d.get("outlier_prob", 0.0), "position_fix.outlier_prob"),
            outlier_std=_nonneg(fix_d.get("outlier_std", 0.0), "position_fix.outlier_std"),
        )
        if fix.outlier_prob > 1.0:
            raise ConfigError("'position_fix.outlier_prob' must be <= 1")
        ini_d = _take(d["initial"], {"position_std", "velocity_std", "attitude_std"}, "initial")
        initial = Initial3DConfig(
            position_std=_positive(ini_d["position_std"], "initial.position_std"),
            velocity_std=_positive(ini_d["velocity_std"], "initial.velocity_std"),
            attitude_std=_positive(ini_d["attitude_std"], "initial.attitude_std"),
        )
    except KeyError as exc:
        raise ConfigError(f"missing required key {exc}") from exc
    return Scenario3DConfig(
        seed=seed, timing=timing, trajectory=traj, imu=imu, position_fix=fix, initial=initial,
        outages_s=_parse_outages(d.get("outages_s"), timing.duration_s),
    )


def load_config3d(path: str | Path) -> Scenario3DConfig:
    """Load and validate a 3D scenario YAML file."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return config3d_from_dict(raw)


def filter3d_from_dict(d: dict[str, Any]) -> FilterConfig3D:
    """Build and validate the ``filter`` section of a 3D config."""
    if "filter" not in _take(d, _ROOT, "<root>"):
        raise ConfigError("missing required section 'filter'")
    f = _take(d["filter"], {"accel_noise_std", "gyro_noise_std", "horizontal_std", "vertical_std",
                            "accel_bias_rw_std", "gyro_bias_rw_std", "accel_bias_initial_std",
                            "gyro_bias_initial_std", "innovation_gate_prob", "gate_recovery_after",
                            "huber_prob"}, "filter")
    try:
        return FilterConfig3D(
            # Strictly positive: they set Q and R, which must keep P / S invertible.
            accel_noise_std=_positive(f["accel_noise_std"], "filter.accel_noise_std"),
            gyro_noise_std=_positive(f["gyro_noise_std"], "filter.gyro_noise_std"),
            horizontal_std=_positive(f["horizontal_std"], "filter.horizontal_std"),
            vertical_std=_positive(f["vertical_std"], "filter.vertical_std"),
            accel_bias_rw_std=_nonneg(f.get("accel_bias_rw_std", 0.0), "filter.accel_bias_rw_std"),
            gyro_bias_rw_std=_nonneg(f.get("gyro_bias_rw_std", 0.0), "filter.gyro_bias_rw_std"),
            accel_bias_initial_std=_positive(f.get("accel_bias_initial_std", 0.05), "filter.accel_bias_initial_std"),
            gyro_bias_initial_std=_positive(f.get("gyro_bias_initial_std", 0.005), "filter.gyro_bias_initial_std"),
            innovation_gate_prob=_gate_prob(f.get("innovation_gate_prob", 0.999)),
            gate_recovery_after=_count(f.get("gate_recovery_after", 5), "filter.gate_recovery_after"),
            huber_prob=_gate_prob(f.get("huber_prob", 0.95), "huber_prob"),
        )
    except KeyError as exc:
        raise ConfigError(f"missing required key {exc} in 'filter'") from exc


def load_filter_config3d(path: str | Path) -> FilterConfig3D:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return filter3d_from_dict(raw)
