"""C++ <-> Python agreement tests. Skipped if the C++ executable is not built.

Build first:  cmake -S . -B build -G Ninja && cmake --build build

Tolerances: the two implementations perform the same operations in a possibly
different order (Eigen vs. NumPy/LAPACK), so results differ only by
floating-point rounding. Measured differences are ~1e-13 m in position over
12,001 steps; we assert 1e-9 m / 1e-9 relative, which is four orders of
magnitude of headroom yet still catches any genuine algorithmic difference
(an algorithmic bug produces differences of order 1e-3 or larger).
"""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path
from typing import Any

import pytest

from aerotrace.config import FilterConfig, config_from_dict
from aerotrace.experiments.cpp_crosscheck import crosscheck, export_inputs, find_replay_binary
from aerotrace.simulation import build_scenario

BINARY = find_replay_binary()
pytestmark = pytest.mark.skipif(BINARY is None, reason="C++ aerotrace_replay not built")

FILTER = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0, bias_initial_std=0.05)


@pytest.mark.parametrize(
    "bias,bias_rw",
    [((0.0, 0.0), 0.0), ((0.04, 0.025), 0.0), ((0.04, 0.025), 1e-3)],
    ids=["no_bias", "constant_bias", "bias_random_walk_model"],
)
def test_cpp_matches_python(base_config_dict: dict[str, Any], bias, bias_rw) -> None:
    d = copy.deepcopy(base_config_dict)
    d["timing"]["duration_s"] = 60.0
    d["outages_s"] = [[20.0, 40.0]]
    d["imu"]["bias"] = list(bias)
    s = build_scenario(config_from_dict(d))
    params = FilterConfig(accel_noise_std=0.05, position_noise_std=2.0, bias_rw_std=bias_rw)
    results = crosscheck(s.inputs, params, BINARY)
    for name, r in results.items():
        assert r["updated_identical"] and r["nan_pattern_identical"], name
        assert r["max_abs_position_m"] < 1e-9, (name, r)
        assert r["max_abs_velocity_mps"] < 1e-9, (name, r)
        assert r["max_abs_bias_mps2"] < 1e-12, (name, r)
        assert r["max_rel_P"] < 1e-9, (name, r)
        assert r["max_abs_innovation_m"] < 1e-9, (name, r)


def test_replay_directory_contains_no_ground_truth(tmp_path: Path, base_config_dict: dict[str, Any]) -> None:
    s = build_scenario(config_from_dict(base_config_dict))
    export_inputs(s.inputs, FILTER, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fixes.csv", "imu.csv", "initial.csv", "params.txt"]


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(BINARY), *args], capture_output=True, text=True)


def test_cpp_rejects_off_grid_fix(tmp_path: Path, base_config_dict: dict[str, Any]) -> None:
    s = build_scenario(config_from_dict(base_config_dict))
    export_inputs(s.inputs, FILTER, tmp_path)
    (tmp_path / "fixes.csv").write_text("t_ns,px,py\n5000000,0.0,0.0\n")
    r = _run("--input", str(tmp_path), "--estimator", "kalman", "--output", str(tmp_path / "o.csv"))
    assert r.returncode == 1
    assert "not on the IMU grid" in r.stderr


def test_cpp_usage_errors() -> None:
    assert _run().returncode == 2
    assert _run("--input", "x", "--estimator", "magic", "--output", "y").returncode == 2


def test_cpp_reports_missing_file(tmp_path: Path) -> None:
    r = _run("--input", str(tmp_path), "--estimator", "kalman", "--output", str(tmp_path / "o.csv"))
    assert r.returncode == 1
    assert "cannot open file" in r.stderr
