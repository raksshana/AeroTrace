"""Shared pytest fixtures for the AeroTrace Python tests."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

_BASE: dict[str, Any] = {
    "seed": 1234,
    "timing": {"duration_s": 20.0, "imu_rate_hz": 100.0, "fix_rate_hz": 1.0},
    "trajectory": {
        "p0": [0.0, 0.0],
        "v0": [0.0, 0.0],
        "a0": [0.0, 0.0],
        "components": [
            {"axis": "x", "amplitude_m": 50.0, "period_s": 60.0, "phase_rad": 0.0},
            {"axis": "y", "amplitude_m": 25.0, "period_s": 30.0, "phase_rad": 0.0},
        ],
    },
    "imu": {"noise_std": 0.05, "bias": [0.0, 0.0]},
    "position_fix": {"noise_std": 2.0},
    "initial": {"position_std": 2.0, "velocity_std": 0.5},
    "outages_s": [],
}


@pytest.fixture
def base_config_dict() -> dict[str, Any]:
    """A fresh, mutable copy of a small valid scenario config."""
    return copy.deepcopy(_BASE)
