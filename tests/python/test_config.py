"""Config loading and validation tests."""

from __future__ import annotations

from typing import Any

import pytest

from aerotrace.config import ConfigError, config_from_dict, load_config

from conftest import CONFIG_DIR


@pytest.mark.parametrize("name", ["default.yaml", "synthetic_outage.yaml"])
def test_shipped_configs_load(name: str) -> None:
    cfg = load_config(CONFIG_DIR / name)
    assert cfg.timing.imu_dt_ns == 10_000_000
    assert cfg.timing.fix_decimation == 100
    assert cfg.timing.num_imu_samples == 12001


def test_shipped_configs_differ_only_in_outages() -> None:
    a = load_config(CONFIG_DIR / "default.yaml")
    b = load_config(CONFIG_DIR / "synthetic_outage.yaml")
    assert a.outages_s == () and b.outages_s == ((40.0, 70.0),)
    assert a.__class__(**{**b.__dict__, "outages_s": ()}) == a


def test_unknown_key_is_rejected(base_config_dict: dict[str, Any]) -> None:
    base_config_dict["imu"]["noise_sdt"] = 0.1
    with pytest.raises(ConfigError, match="noise_sdt"):
        config_from_dict(base_config_dict)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("timing", "imu_rate_hz", 300.0),   # 1e9/300 is not a whole number of ns
        ("timing", "fix_rate_hz", 3.0),     # 100 Hz is not a multiple of 3 Hz
        ("timing", "duration_s", 20.005),   # not a whole number of IMU periods
        ("imu", "noise_std", -0.1),
        ("initial", "velocity_std", 0.0),   # P0 would be singular
    ],
)
def test_invalid_values_are_rejected(
    base_config_dict: dict[str, Any], section: str, key: str, value: float
) -> None:
    base_config_dict[section][key] = value
    with pytest.raises(ConfigError):
        config_from_dict(base_config_dict)


@pytest.mark.parametrize(
    "outages",
    [[[5.0, 5.0]], [[6.0, 5.0]], [[-1.0, 2.0]], [[1.0, 5.0], [4.0, 8.0]]],
    ids=["empty", "reversed", "negative", "overlapping"],
)
def test_invalid_outages_are_rejected(base_config_dict: dict[str, Any], outages: list) -> None:
    base_config_dict["outages_s"] = outages
    with pytest.raises(ConfigError):
        config_from_dict(base_config_dict)
