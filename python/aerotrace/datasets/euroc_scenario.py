"""Turn a EuRoC recording into an estimator run with *synthetic* position aiding.

EuRoC has no GNSS. Following the "controlled synthetic aiding" design, the
estimator receives:

* the **real** IMU samples (unchanged, timestamps rebased to the run start);
* **synthetic** position fixes: the reference position at chosen IMU
  timestamps plus Gaussian noise of declared size (an abstract absolute
  position sensor, *not* real satellite data), with optional outages and
  outliers;
* an initial estimate from a **static alignment** on the real IMU (tilt and
  gyro bias, IMU only) plus a heading supplied by an external aid, modelled
  as the reference heading with a random error of declared size.

The reference trajectory goes only to evaluation. The run starts at the
*end* of the alignment window, so the initial estimate uses no IMU data
from the future.

Random streams (fixed order, new ones appended at the end):
``position_fix``, ``initial``, ``outliers``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from aerotrace.config import ConfigError, _nonneg, _positive, _take
from aerotrace.config3d import FilterConfig3D, filter3d_from_dict
from aerotrace.datasets.euroc import EurocSequence, resample_reference
from aerotrace.estimation.alignment import MAX_GYRO_STD, StaticAlignment, attitude_from_up_and_north, static_alignment
from aerotrace.geometry import quat_conjugate, quat_exp, quat_multiply, rotate
from aerotrace.simulation.outages import outage_mask
from aerotrace.simulation.sensors3d import inject_outliers3
from aerotrace.types3d import (
    EstimatorInputs3D,
    ImuStream3D,
    InitialEstimate3D,
    PositionFixStream3D,
    ReferenceTrajectory3D,
)

STREAM_ORDER_EUROC = ("position_fix", "initial", "outliers")


@dataclass(frozen=True)
class EurocRunConfig:
    """A EuRoC run (see ``configs/euroc_mh01.yaml`` for documented values).

    Attributes:
        seed: master seed for the synthetic parts (fix noise, heading error, outliers).
        path: sequence ``.zip`` or folder (relative paths are relative to the config file's repo).
        align_start_s: start of the at-rest alignment window, seconds after the
            first reference sample.
        align_s: alignment window length (s); the run starts at its end.
        align_max_gyro_std: stillness limit for the alignment window (rad/s,
            per-axis gyro std); raise only for a vehicle resting with motors on.
        end_s: end of the run, seconds after the first reference sample (None = reference end).
        fix_rate_hz: synthetic position-fix rate (must divide the IMU rate).
        horizontal_std, vertical_std: synthetic fix noise (m), also given to the filter as R.
        outlier_prob, outlier_std: optional synthetic outliers.
        position_std: initial position error std (m), drawn and declared.
        velocity_std: declared initial velocity std (m/s); the estimate is 0 (at rest).
        attitude_std: heading-aid error std (rad), drawn; also the declared
            per-axis attitude std (it exceeds the tilt error left by the alignment).
        outages_s: fix outages, seconds after the run start.
    """

    seed: int
    path: Path
    align_start_s: float
    align_s: float
    end_s: float | None
    fix_rate_hz: float
    horizontal_std: float
    vertical_std: float
    outlier_prob: float
    outlier_std: float
    position_std: float
    velocity_std: float
    attitude_std: float
    outages_s: tuple[tuple[float, float], ...]
    align_max_gyro_std: float = MAX_GYRO_STD


@dataclass(frozen=True)
class EurocScenario:
    """A built EuRoC run. ``inputs`` go to estimators; the rest is evaluation-only."""

    name: str
    reference: ReferenceTrajectory3D
    inputs: EstimatorInputs3D
    all_fixes: PositionFixStream3D
    fix_available: np.ndarray
    fix_is_outlier: np.ndarray
    outage_windows_s: tuple[tuple[float, float], ...]
    alignment: StaticAlignment
    t0_ns: int  # absolute dataset timestamp of the run start (t = 0)
    seed: int


def make_rngs_euroc(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(STREAM_ORDER_EUROC))
    return {name: np.random.default_rng(ss) for name, ss in zip(STREAM_ORDER_EUROC, children)}


def build_euroc_scenario(seq: EurocSequence, cfg: EurocRunConfig) -> EurocScenario:
    ref_raw, imu = seq.reference, seq.imu
    r0 = int(ref_raw.t_ns[0])
    a0 = r0 + round(cfg.align_start_s * 1e9)
    a1 = a0 + round(cfg.align_s * 1e9)
    t_end = int(ref_raw.t_ns[-1]) if cfg.end_s is None else r0 + round(cfg.end_s * 1e9)
    if t_end > ref_raw.t_ns[-1] or a1 >= t_end:
        raise ValueError("run window must lie inside the reference span and after the alignment window")

    in_align = (imu.t_ns >= a0) & (imu.t_ns < a1)
    alignment = static_alignment(imu.accel[in_align], imu.gyro[in_align], cfg.align_max_gyro_std)

    run = (imu.t_ns >= a1) & (imu.t_ns <= t_end)
    t_abs = imu.t_ns[run]
    t0 = int(t_abs[0])
    t_ns = t_abs - t0
    run_imu = ImuStream3D(t_ns=t_ns, accel=imu.accel[run].copy(), gyro=imu.gyro[run].copy())
    ref = resample_reference(ref_raw, t_abs)
    ref = ReferenceTrajectory3D(t_ns=t_ns.copy(), position=ref.position, velocity=ref.velocity,
                                orientation=ref.orientation, accel_bias=ref.accel_bias, gyro_bias=ref.gyro_bias)

    rngs = make_rngs_euroc(cfg.seed)
    dec = seq.imu_noise.rate_hz / cfg.fix_rate_hz
    if abs(dec - round(dec)) > 1e-9 or round(dec) < 1:
        raise ValueError("fix_rate_hz must divide the IMU rate")
    idx = np.arange(0, t_ns.size, round(dec))
    std = np.array([cfg.horizontal_std, cfg.horizontal_std, cfg.vertical_std])
    all_fixes = PositionFixStream3D(t_ns=t_ns[idx].copy(),
                                    position=ref.position[idx] + rngs["position_fix"].normal(size=(idx.size, 3)) * std)
    all_fixes, is_outlier = inject_outliers3(all_fixes, cfg.outlier_prob, cfg.outlier_std, rngs["outliers"])
    available = ~outage_mask(all_fixes.t_ns, cfg.outages_s)
    fixes = PositionFixStream3D(all_fixes.t_ns[available].copy(), all_fixes.position[available].copy())

    # Initial estimate. Heading aid: reference north seen from the body,
    # rotated by a random heading error about world-up.
    z = rngs["initial"].normal(size=4)
    north_b = rotate(quat_conjugate(ref.orientation[0]), np.array([0.0, 1.0, 0.0]))
    q_level = attitude_from_up_and_north(alignment.up_body, north_b)
    q0 = quat_multiply(quat_exp(np.array([0.0, 0.0, z[3] * cfg.attitude_std])), q_level)
    initial = InitialEstimate3D(
        position=ref.position[0] + z[0:3] * cfg.position_std,
        velocity=np.zeros(3),
        orientation=q0,
        position_std=cfg.position_std, velocity_std=cfg.velocity_std, attitude_std=cfg.attitude_std,
        accel_bias=np.zeros(3), gyro_bias=alignment.gyro_bias.copy(),
    )
    return EurocScenario(
        name=seq.name, reference=ref, inputs=EstimatorInputs3D(imu=run_imu, fixes=fixes, initial=initial),
        all_fixes=all_fixes, fix_available=available, fix_is_outlier=is_outlier,
        outage_windows_s=cfg.outages_s, alignment=alignment, t0_ns=t0, seed=cfg.seed,
    )


_ROOT = {"seed", "dataset", "position_fix", "initial", "outages_s", "filter"}


def euroc_config_from_dict(d: dict[str, Any], base_dir: Path) -> EurocRunConfig:
    d = _take(d, _ROOT, "<root>")
    seed = d.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError("'seed' must be a non-negative integer")
    try:
        ds = _take(d["dataset"], {"path", "align_start_s", "align_s", "end_s", "align_max_gyro_std"}, "dataset")
        fx = _take(d["position_fix"], {"rate_hz", "horizontal_std", "vertical_std", "outlier_prob", "outlier_std"},
                   "position_fix")
        ini = _take(d["initial"], {"position_std", "velocity_std", "attitude_std"}, "initial")
        path = Path(ds["path"])
        end_s = ds.get("end_s")
        outages = []
        for w in d.get("outages_s") or []:
            if not (isinstance(w, (list, tuple)) and len(w) == 2 and 0 <= float(w[0]) < float(w[1])):
                raise ConfigError(f"outage window {w!r} must be [start, end] with 0 <= start < end")
            outages.append((float(w[0]), float(w[1])))
        cfg = EurocRunConfig(
            seed=seed, path=path if path.is_absolute() else base_dir / path,
            align_start_s=_nonneg(ds["align_start_s"], "dataset.align_start_s"),
            align_s=_positive(ds["align_s"], "dataset.align_s"),
            end_s=None if end_s is None else _positive(end_s, "dataset.end_s"),
            align_max_gyro_std=_positive(ds.get("align_max_gyro_std", MAX_GYRO_STD), "dataset.align_max_gyro_std"),
            fix_rate_hz=_positive(fx["rate_hz"], "position_fix.rate_hz"),
            horizontal_std=_positive(fx["horizontal_std"], "position_fix.horizontal_std"),
            vertical_std=_positive(fx["vertical_std"], "position_fix.vertical_std"),
            outlier_prob=_nonneg(fx.get("outlier_prob", 0.0), "position_fix.outlier_prob"),
            outlier_std=_nonneg(fx.get("outlier_std", 0.0), "position_fix.outlier_std"),
            position_std=_positive(ini["position_std"], "initial.position_std"),
            velocity_std=_positive(ini["velocity_std"], "initial.velocity_std"),
            attitude_std=_positive(ini["attitude_std"], "initial.attitude_std"),
            outages_s=tuple(outages),
        )
    except KeyError as exc:
        raise ConfigError(f"missing required key {exc}") from exc
    if cfg.outlier_prob > 1.0:
        raise ConfigError("'position_fix.outlier_prob' must be <= 1")
    if not math.isfinite(cfg.align_start_s + cfg.align_s):
        raise ConfigError("alignment window must be finite")
    return cfg


def load_euroc_config(path: str | Path) -> tuple[EurocRunConfig, FilterConfig3D]:
    """Load a EuRoC run config and its filter section. Relative data paths are
    resolved against the repository root (the parent of ``configs/``)."""
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    base = path.resolve().parent.parent
    if "filter" not in raw:
        raise ConfigError("missing required section 'filter'")
    return euroc_config_from_dict(raw, base), filter3d_from_dict({"filter": raw["filter"]})
