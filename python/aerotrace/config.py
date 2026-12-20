"""Scenario configuration: YAML file -> validated, immutable dataclasses.

Every number that affects a run lives in a config file, so a run is fully
described by (config file, software revision). Unknown keys are rejected so
that a typo such as ``noise_sdt`` fails loudly instead of silently using a
default.

Noise assumptions (documented here because they define the experiment):

* Accelerometer noise is zero-mean, white, Gaussian, independent between the
  x and y axes and between samples, with per-sample standard deviation
  ``imu.noise_std`` (m/s^2). A datasheet usually gives a noise *density*
  ``n_a`` in (m/s^2)/sqrt(Hz); the equivalent per-sample std at sample rate
  ``f`` is ``n_a * sqrt(f)``.
* An optional accelerometer bias can be added: initial value ``imu.bias``
  (m/s^2), optionally drifting as a random walk with intensity
  ``imu.bias_rw_std`` (m/s^2/sqrt(s)): each IMU step the bias changes by
  ``N(0, bias_rw_std^2 * dt)`` per axis, so after time T its std is
  ``bias_rw_std * sqrt(T)``. 0 (the default) means a constant bias.
* Position-fix noise is zero-mean, white, Gaussian, independent between axes
  and between fixes, with standard deviation ``position_fix.noise_std`` (m).
* Optional outliers: each fix independently, with probability
  ``position_fix.outlier_prob``, gets an *additional* zero-mean Gaussian error
  with per-axis std ``position_fix.outlier_std`` (m). This is a simple,
  labelled stand-in for gross GNSS errors (e.g. multipath); real outliers are
  often biased and come in bursts, which this model does not capture.
* The initial estimate error is Gaussian with independent per-component
  standard deviations ``initial.position_std`` and ``initial.velocity_std``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from aerotrace.types import NS_PER_S


class ConfigError(ValueError):
    """Raised when a configuration is malformed or physically inconsistent."""


def _take(d: dict[str, Any], allowed: set[str], section: str) -> dict[str, Any]:
    if not isinstance(d, dict):
        raise ConfigError(f"section '{section}' must be a mapping")
    unknown = set(d) - allowed
    if unknown:
        raise ConfigError(f"unknown key(s) in '{section}': {sorted(unknown)}")
    return d


def _vec2(value: Any, name: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"'{name}' must be a list of two numbers") from exc
    return (x, y)


def _nonneg(value: Any, name: str) -> float:
    v = float(value)
    if not v >= 0.0:  # also rejects NaN
        raise ConfigError(f"'{name}' must be >= 0, got {value}")
    return v


def _positive(value: Any, name: str) -> float:
    v = float(value)
    if not v > 0.0:
        raise ConfigError(f"'{name}' must be > 0, got {value}")
    return v


@dataclass(frozen=True)
class SinusoidComponent:
    """One term ``amplitude_m * sin(2*pi*t/period_s + phase_rad)`` on one axis."""

    axis: str  # "x" or "y"
    amplitude_m: float
    period_s: float
    phase_rad: float = 0.0


@dataclass(frozen=True)
class TrajectoryConfig:
    """Analytic trajectory: polynomial (up to quadratic) plus sinusoids.

    ``p(t) = p0 + v0*t + 0.5*a0*t^2 + sum_k A_k sin(w_k t + phi_k) e_axis(k)``
    """

    p0: tuple[float, float] = (0.0, 0.0)
    v0: tuple[float, float] = (0.0, 0.0)
    a0: tuple[float, float] = (0.0, 0.0)
    components: tuple[SinusoidComponent, ...] = ()


@dataclass(frozen=True)
class TimingConfig:
    duration_s: float
    imu_rate_hz: float
    fix_rate_hz: float

    @property
    def imu_dt_ns(self) -> int:
        return round(NS_PER_S / self.imu_rate_hz)

    @property
    def fix_decimation(self) -> int:
        """Number of IMU samples between consecutive position fixes."""
        return round(self.imu_rate_hz / self.fix_rate_hz)

    @property
    def num_imu_samples(self) -> int:
        """Samples at t = 0, dt, ..., duration (both endpoints included)."""
        return round(self.duration_s * self.imu_rate_hz) + 1


@dataclass(frozen=True)
class ImuConfig:
    noise_std: float  # m/s^2, per sample, per axis
    bias: tuple[float, float] = (0.0, 0.0)  # m/s^2, initial bias b(0)
    bias_rw_std: float = 0.0  # m/s^2/sqrt(s), bias random-walk intensity (0 = constant)


@dataclass(frozen=True)
class PositionFixConfig:
    noise_std: float  # m, per axis
    outlier_prob: float = 0.0  # probability that a fix is an outlier (0 = none)
    outlier_std: float = 0.0  # m per axis, extra error of an outlier fix


@dataclass(frozen=True)
class InitialConfig:
    position_std: float  # m, per axis
    velocity_std: float  # m/s, per axis


@dataclass(frozen=True)
class FilterConfig:
    """The estimator's *assumed* noise model (what the filter believes).

    Kept separate from the simulator's true noise settings on purpose: in the
    real world the filter never knows the true noise exactly. When these equal
    the simulator values the filter is "matched" (the idealized case); making
    them differ is how mismatch experiments are run.

    Attributes:
        accel_noise_std: assumed per-sample accelerometer white-noise std (m/s^2).
        position_noise_std: assumed per-axis position-fix noise std (m) -> R.
        model_accel_std: extra per-sample acceleration std (m/s^2) covering
            model error not caused by sensor noise (e.g. holding acceleration
            constant across a sample interval). Added in quadrature to
            ``accel_noise_std`` when forming Q. Default 0.
        innovation_gate_prob: gated filter only. A fix is rejected when its
            NIS exceeds the chi^2_2 quantile at this probability, i.e. an
            honest filter wrongly rejects a fraction (1 - prob) of good fixes.
            Default 0.999 (threshold 13.8).
        gate_recovery_after: gated filter with lockout recovery only. After
            this many consecutive fixes fail the gate, the covariance is reset
            to its start-up value and the fix is applied. Default 5.
        huber_prob: Huber filter only. Fixes with NIS below the chi^2_2
            quantile at this probability get full weight; beyond it, weight
            ``k / sqrt(NIS)`` with ``k = sqrt(quantile)``. Default 0.95
            (k = 2.45), so ~5 % of good fixes are mildly down-weighted.
        bias_initial_std: bias-estimating filter only. Prior std of each
            accelerometer-bias component (m/s^2); the initial bias estimate
            is 0 because the bias is unknown at start-up.
        bias_rw_std: bias-estimating filter only. Bias random-walk intensity
            (m/s^2/sqrt(s)): how fast the filter allows the bias to wander.
            0 means "constant bias", which matches this simulator.
    """

    accel_noise_std: float
    position_noise_std: float
    model_accel_std: float = 0.0
    bias_initial_std: float = 0.05
    bias_rw_std: float = 0.0
    innovation_gate_prob: float = 0.999
    gate_recovery_after: int = 5
    huber_prob: float = 0.95


@dataclass(frozen=True)
class ScenarioConfig:
    seed: int
    timing: TimingConfig
    trajectory: TrajectoryConfig
    imu: ImuConfig
    position_fix: PositionFixConfig
    initial: InitialConfig
    outages_s: tuple[tuple[float, float], ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Parsing and validation
# ---------------------------------------------------------------------------

def _parse_timing(d: dict[str, Any]) -> TimingConfig:
    d = _take(d, {"duration_s", "imu_rate_hz", "fix_rate_hz"}, "timing")
    t = TimingConfig(
        duration_s=_positive(d["duration_s"], "timing.duration_s"),
        imu_rate_hz=_positive(d["imu_rate_hz"], "timing.imu_rate_hz"),
        fix_rate_hz=_positive(d["fix_rate_hz"], "timing.fix_rate_hz"),
    )
    # The integer-nanosecond grid must be exact; otherwise timestamps drift.
    if abs(NS_PER_S / t.imu_rate_hz - t.imu_dt_ns) > 1e-6:
        raise ConfigError("1e9 / imu_rate_hz must be a whole number of nanoseconds")
    if t.fix_rate_hz > t.imu_rate_hz or abs(t.imu_rate_hz / t.fix_rate_hz - t.fix_decimation) > 1e-9:
        raise ConfigError("imu_rate_hz must be an integer multiple of fix_rate_hz")
    if abs(t.duration_s * t.imu_rate_hz - (t.num_imu_samples - 1)) > 1e-6:
        raise ConfigError("duration_s must be a whole number of IMU periods")
    return t


def _parse_trajectory(d: dict[str, Any]) -> TrajectoryConfig:
    d = _take(d, {"p0", "v0", "a0", "components"}, "trajectory")
    comps = []
    for i, c in enumerate(d.get("components") or []):
        c = _take(c, {"axis", "amplitude_m", "period_s", "phase_rad"}, f"trajectory.components[{i}]")
        axis = str(c["axis"])
        if axis not in ("x", "y"):
            raise ConfigError(f"trajectory.components[{i}].axis must be 'x' or 'y'")
        comps.append(
            SinusoidComponent(
                axis=axis,
                amplitude_m=float(c["amplitude_m"]),
                period_s=_positive(c["period_s"], f"trajectory.components[{i}].period_s"),
                phase_rad=float(c.get("phase_rad", 0.0)),
            )
        )
    return TrajectoryConfig(
        p0=_vec2(d.get("p0", (0, 0)), "trajectory.p0"),
        v0=_vec2(d.get("v0", (0, 0)), "trajectory.v0"),
        a0=_vec2(d.get("a0", (0, 0)), "trajectory.a0"),
        components=tuple(comps),
    )


def _parse_outages(raw: Any, duration_s: float) -> tuple[tuple[float, float], ...]:
    windows = []
    for i, w in enumerate(raw or []):
        start, end = _vec2(w, f"outages_s[{i}]")
        if not (0.0 <= start < end):
            raise ConfigError(f"outages_s[{i}] must satisfy 0 <= start < end, got {w}")
        if start > duration_s:
            raise ConfigError(f"outages_s[{i}] starts after the scenario ends")
        windows.append((start, end))
    windows.sort()
    for (s0, e0), (s1, _) in zip(windows, windows[1:]):
        if s1 < e0:
            raise ConfigError(f"outage windows overlap: [{s0}, {e0}) and [{s1}, ...)")
    return tuple(windows)


_ROOT_KEYS = {"seed", "timing", "trajectory", "imu", "position_fix", "initial", "outages_s", "filter"}


def _gate_prob(value: Any, name: str = "innovation_gate_prob") -> float:
    v = float(value)
    if not 0.0 < v < 1.0:
        raise ConfigError(f"'filter.{name}' must be in (0, 1), got {value}")
    return v


def _count(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(f"'{name}' must be an integer >= 1, got {value!r}")
    return value


def filter_config_from_dict(d: dict[str, Any]) -> FilterConfig:
    """Build and validate a :class:`FilterConfig` from the root config dict."""
    if "filter" not in _take(d, _ROOT_KEYS, "<root>"):
        raise ConfigError("missing required section 'filter'")
    f = _take(
        d["filter"],
        {"accel_noise_std", "position_noise_std", "model_accel_std", "bias_initial_std",
         "bias_rw_std", "innovation_gate_prob", "gate_recovery_after", "huber_prob"},
        "filter",
    )
    try:
        return FilterConfig(
            accel_noise_std=_nonneg(f["accel_noise_std"], "filter.accel_noise_std"),
            # Strictly positive: R = sigma^2 I must be invertible.
            position_noise_std=_positive(f["position_noise_std"], "filter.position_noise_std"),
            model_accel_std=_nonneg(f.get("model_accel_std", 0.0), "filter.model_accel_std"),
            # Strictly positive: the augmented P0 must be positive definite.
            bias_initial_std=_positive(f.get("bias_initial_std", 0.05), "filter.bias_initial_std"),
            bias_rw_std=_nonneg(f.get("bias_rw_std", 0.0), "filter.bias_rw_std"),
            innovation_gate_prob=_gate_prob(f.get("innovation_gate_prob", 0.999)),
            gate_recovery_after=_count(f.get("gate_recovery_after", 5), "filter.gate_recovery_after"),
            huber_prob=_gate_prob(f.get("huber_prob", 0.95), "huber_prob"),
        )
    except KeyError as exc:
        raise ConfigError(f"missing required key {exc} in 'filter'") from exc


def config_from_dict(d: dict[str, Any]) -> ScenarioConfig:
    """Build and validate a :class:`ScenarioConfig` from a plain dict.

    The optional ``filter`` section is the estimator's configuration and is
    parsed separately by :func:`filter_config_from_dict`.
    """
    d = _take(d, _ROOT_KEYS, "<root>")
    seed = d["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError("'seed' must be a non-negative integer")
    timing = _parse_timing(d["timing"])

    imu_d = _take(d["imu"], {"noise_std", "bias", "bias_rw_std"}, "imu")
    fix_d = _take(d["position_fix"], {"noise_std", "outlier_prob", "outlier_std"}, "position_fix")
    outlier_prob = _nonneg(fix_d.get("outlier_prob", 0.0), "position_fix.outlier_prob")
    if outlier_prob > 1.0:
        raise ConfigError("'position_fix.outlier_prob' must be <= 1")
    init_d = _take(d["initial"], {"position_std", "velocity_std"}, "initial")

    return ScenarioConfig(
        seed=seed,
        timing=timing,
        trajectory=_parse_trajectory(d.get("trajectory") or {}),
        imu=ImuConfig(
            noise_std=_nonneg(imu_d["noise_std"], "imu.noise_std"),
            bias=_vec2(imu_d.get("bias", (0, 0)), "imu.bias"),
            bias_rw_std=_nonneg(imu_d.get("bias_rw_std", 0.0), "imu.bias_rw_std"),
        ),
        position_fix=PositionFixConfig(
            noise_std=_nonneg(fix_d["noise_std"], "position_fix.noise_std"),
            outlier_prob=outlier_prob,
            outlier_std=_nonneg(fix_d.get("outlier_std", 0.0), "position_fix.outlier_std"),
        ),
        initial=InitialConfig(
            # Strictly positive: P0 must be invertible / positive definite.
            position_std=_positive(init_d["position_std"], "initial.position_std"),
            velocity_std=_positive(init_d["velocity_std"], "initial.velocity_std"),
        ),
        outages_s=_parse_outages(d.get("outages_s"), timing.duration_s),
    )


def load_config(path: str | Path) -> ScenarioConfig:
    """Load and validate a scenario configuration from a YAML file."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    try:
        return config_from_dict(raw)
    except KeyError as exc:
        raise ConfigError(f"missing required key {exc} in {path}") from exc


def load_filter_config(path: str | Path) -> FilterConfig:
    """Load and validate the ``filter`` section of a YAML config file."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return filter_config_from_dict(raw)
