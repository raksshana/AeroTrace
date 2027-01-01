"""YAML sections for the camera experiments: ``camera`` (simulated camera) and ``msckf``.

Unknown keys are rejected; omitted keys take the documented dataclass
defaults (``simulation.camera3d.CameraSimConfig``,
``estimation.msckf.MsckfConfig``). Invalid values raise :class:`ConfigError`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from aerotrace.config import ConfigError, _positive, _take
from aerotrace.config3d import FilterConfig3D, Scenario3DConfig, load_config3d, load_filter_config3d
from aerotrace.estimation.msckf import MsckfConfig
from aerotrace.simulation.camera3d import CameraSimConfig

if TYPE_CHECKING:
    from aerotrace.datasets.euroc_scenario import EurocRunConfig

_TUPLE_FIELDS = {"p_BC", "box_min", "box_max"}
EUROC_MODES = {"mono", "stereo", "stereo_no_rest"}


def _section(cls: type, d: Any, name: str) -> Any:
    names = {f.name: f for f in dataclasses.fields(cls)}
    d = _take(d or {}, set(names), name)
    kw: dict[str, Any] = {}
    for key, value in d.items():
        if key in _TUPLE_FIELDS:
            try:
                kw[key] = tuple(float(v) for v in value)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"'{name}.{key}' must be a list of numbers") from exc
            if len(kw[key]) != 3:
                raise ConfigError(f"'{name}.{key}' must have three entries")
        elif names[key].type == "bool":
            if not isinstance(value, bool):
                raise ConfigError(f"'{name}.{key}' must be true or false")
            kw[key] = value
        elif names[key].type in ("int",):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ConfigError(f"'{name}.{key}' must be an integer")
            kw[key] = value
        else:
            try:
                kw[key] = float(value)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"'{name}.{key}' must be a number") from exc
    try:
        return cls(**kw)
    except ValueError as exc:
        raise ConfigError(f"section '{name}': {exc}") from exc


def camera_sim_from_dict(d: Any) -> CameraSimConfig:
    return _section(CameraSimConfig, d, "camera")


def msckf_from_dict(d: Any) -> MsckfConfig:
    return _section(MsckfConfig, d, "msckf")


@dataclass(frozen=True)
class MsckfSimConfig:
    """A simulated MSCKF experiment: 3D scenario + initial-error override + camera + filter."""

    scenario_path: Path
    scenario: Scenario3DConfig
    imu_filter: FilterConfig3D
    camera: CameraSimConfig
    msckf: MsckfConfig


def load_msckf_sim_config(path: str | Path) -> MsckfSimConfig:
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    d = _take(raw if isinstance(raw, dict) else None, {"scenario", "initial", "camera", "msckf"}, "<root>")
    if "scenario" not in d:
        raise ConfigError("missing required key 'scenario'")
    sp = Path(d["scenario"])
    sp = sp if sp.is_absolute() else path.resolve().parent / sp
    scen = load_config3d(sp)
    if "initial" in d:
        ini = _take(d["initial"], {"position_std", "velocity_std", "attitude_std"}, "initial")
        scen = dataclasses.replace(scen, initial=dataclasses.replace(
            scen.initial, **{k: _positive(v, f"initial.{k}") for k, v in ini.items()}))
    return MsckfSimConfig(scenario_path=sp, scenario=scen, imu_filter=load_filter_config3d(sp),
                          camera=camera_sim_from_dict(d.get("camera")), msckf=msckf_from_dict(d.get("msckf")))


@dataclass(frozen=True)
class MsckfEurocConfig:
    """MSCKF on EuRoC: which runs, the IMU noise scale, start and filter settings.

    Attributes:
        runs: (config path, run config, IMU filter config) per sequence.
        imu_noise_scale: multiplier on the IMU white-noise stds.
        initial_position_std: initial position error std (m), drawn and declared.
        windows: sliding-window lengths to compare (``max_clones``).
        msckf: camera settings (``max_clones`` is taken from ``windows``).
        modes: camera set-ups to compare: ``mono`` (cam0), ``stereo``
            (cam0 + cam1) and ``stereo_no_rest`` (stereo with rest detection
            switched off).
        max_epipolar_px: stereo matches farther than this (Sampson distance,
            px) from the calibrated epipolar constraint are discarded.
    """

    runs: tuple[tuple[Path, EurocRunConfig, FilterConfig3D], ...]
    imu_noise_scale: float
    initial_position_std: float
    windows: tuple[int, ...]
    msckf: MsckfConfig
    modes: tuple[str, ...] = ("mono",)
    max_epipolar_px: float = 1.0


def load_msckf_euroc_config(path: str | Path) -> MsckfEurocConfig:
    from aerotrace.datasets.euroc_scenario import load_euroc_config

    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    d = _take(raw if isinstance(raw, dict) else None,
              {"runs", "imu_noise_scale", "initial_position_std", "windows", "msckf", "modes",
               "max_epipolar_px"}, "<root>")
    try:
        runs = []
        for r in d["runs"]:
            rp = Path(r)
            rp = rp if rp.is_absolute() else path.resolve().parent / rp
            runs.append((rp, *load_euroc_config(rp)))
        windows = tuple(d["windows"])
        ms = d.get("msckf") or {}
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"missing or invalid key {exc}") from exc
    if not runs or not windows or any(not isinstance(w, int) or isinstance(w, bool) or w < 3 for w in windows):
        raise ConfigError("need at least one run and integer windows >= 3")
    if "max_clones" in ms:
        raise ConfigError("'msckf.max_clones' is set by 'windows' here")
    modes = tuple(d.get("modes", ["mono"]) or [])
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= EUROC_MODES:
        raise ConfigError(f"'modes' must be distinct entries of {sorted(EUROC_MODES)}")
    return MsckfEurocConfig(runs=tuple(runs), imu_noise_scale=_positive(d["imu_noise_scale"], "imu_noise_scale"),
                            initial_position_std=_positive(d["initial_position_std"], "initial_position_std"),
                            windows=windows, msckf=msckf_from_dict(ms), modes=modes,
                            max_epipolar_px=_positive(d.get("max_epipolar_px", 1.0), "max_epipolar_px"))
