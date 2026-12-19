"""Cross-check the C++ estimators against the Python reference implementation.

Python exports one scenario's *estimator inputs* (never ground truth) to a
replay directory, runs the C++ ``aerotrace_replay`` executable on it via
``subprocess``, reads the C++ history back, and compares it with the Python
history for the same inputs, element by element.

Usage::

    cmake -S . -B build -G Ninja && cmake --build build
    python -m aerotrace.experiments.cpp_crosscheck --config configs/synthetic_outage.yaml --bias 0.05

Replay directory format (see ``include/aerotrace/io.hpp``):
    imu.csv, fixes.csv, initial.csv, params.txt

Floats are written with ``repr`` (shortest string that round-trips exactly)
and the C++ side writes 17 significant digits, so file I/O adds no error.
Remaining differences come only from floating-point operation order (Eigen
vs. NumPy/LAPACK), and are reported explicitly.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from aerotrace.config import FilterConfig, load_config, load_filter_config
from aerotrace.estimation import run_bias_kalman_filter, run_dead_reckoning, run_kalman_filter
from aerotrace.experiments.run_2d import REPO_ROOT
from aerotrace.simulation import build_scenario
from aerotrace.types import EstimateHistory, EstimatorInputs

#: FilterConfig fields understood by the C++ replay program.
CPP_PARAMS = ("accel_noise_std", "position_noise_std", "model_accel_std",
              "bias_initial_std", "bias_rw_std")

#: C++ estimator name -> (Python function, label)
ESTIMATORS = {
    "dead_reckoning": (run_dead_reckoning, "Dead reckoning"),
    "kalman": (run_kalman_filter, "Kalman filter"),
    "bias_kalman": (run_bias_kalman_filter, "Bias-estimating KF"),
}


def find_replay_binary() -> Path | None:
    """Locate ``aerotrace_replay``: $AEROTRACE_REPLAY, else build/aerotrace_replay."""
    env = os.environ.get("AEROTRACE_REPLAY")
    candidate = Path(env) if env else REPO_ROOT / "build" / "aerotrace_replay"
    return candidate if candidate.is_file() and os.access(candidate, os.X_OK) else None


def export_inputs(inputs: EstimatorInputs, params: FilterConfig, directory: Path) -> None:
    """Write estimator inputs to a replay directory. Contains no ground truth."""
    directory.mkdir(parents=True, exist_ok=True)

    def rows(t_ns: np.ndarray, xy: np.ndarray) -> str:
        return "".join(f"{int(t)},{float(a)!r},{float(b)!r}\n" for t, (a, b) in zip(t_ns, xy))

    (directory / "imu.csv").write_text("t_ns,ax,ay\n" + rows(inputs.imu.t_ns, inputs.imu.accel))
    (directory / "fixes.csv").write_text("t_ns,px,py\n" + rows(inputs.fixes.t_ns, inputs.fixes.position))
    header = [f"x0_{i}" for i in range(4)] + [f"P0_{i}{j}" for i in range(4) for j in range(4)]
    values = [repr(float(v)) for v in np.r_[inputs.initial.x0, inputs.initial.P0.ravel()]]
    (directory / "initial.csv").write_text(",".join(header) + "\n" + ",".join(values) + "\n")
    # Only the parameters the C++ estimators implement (innovation gating is
    # Python-only for now). The C++ reader rejects unknown keys on purpose.
    (directory / "params.txt").write_text(
        "".join(f"{k}={float(getattr(params, k))!r}\n" for k in CPP_PARAMS)
    )


def read_history(path: Path) -> EstimateHistory:
    """Parse a C++ history CSV into an :class:`EstimateHistory`."""
    with open(path, encoding="utf-8") as f:
        label = f.readline().lstrip("# ").strip()
        header = f.readline().strip().split(",")
    n = sum(1 for h in header if h.startswith("x_"))
    data = np.loadtxt(path, delimiter=",", skiprows=2, ndmin=2)
    col = {h: i for i, h in enumerate(header)}
    x = data[:, [col[f"x_{i}"] for i in range(n)]]
    P = data[:, [col[f"P_{i}_{j}"] for i in range(n) for j in range(n)]].reshape(-1, n, n)
    S = data[:, [col[c] for c in ("S_00", "S_01", "S_10", "S_11")]].reshape(-1, 2, 2)
    return EstimateHistory(
        label=label,
        t_ns=data[:, col["t_ns"]].astype(np.int64),
        x=x, P=P,
        updated=data[:, col["updated"]].astype(bool),
        innovation=data[:, [col["innov_x"], col["innov_y"]]],
        S=S,
    )


def run_cpp(binary: Path, directory: Path, estimator: str, output: Path) -> tuple[EstimateHistory, float]:
    """Run the C++ replay; return its history and its self-reported replay time (us)."""
    proc = subprocess.run(
        [str(binary), "--input", str(directory), "--estimator", estimator, "--output", str(output)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"aerotrace_replay failed ({proc.returncode}): {proc.stderr.strip()}")
    replay_us = float(proc.stdout.strip().split("replay_us=")[1])
    return read_history(output), replay_us


def compare(py: EstimateHistory, cpp: EstimateHistory) -> dict[str, float | bool]:
    """Element-wise differences between two histories (NaN positions must match)."""
    if not np.array_equal(py.t_ns, cpp.t_ns):
        raise ValueError("timestamps differ")
    m = py.updated
    return {
        "updated_identical": bool(np.array_equal(py.updated, cpp.updated)),
        "nan_pattern_identical": bool(np.array_equal(np.isnan(py.innovation), np.isnan(cpp.innovation))),
        "max_abs_position_m": float(np.max(np.abs(py.x[:, :2] - cpp.x[:, :2]))),
        "max_abs_velocity_mps": float(np.max(np.abs(py.x[:, 2:4] - cpp.x[:, 2:4]))),
        "max_abs_bias_mps2": float(np.max(np.abs(py.x[:, 4:] - cpp.x[:, 4:]))) if py.x.shape[1] > 4 else 0.0,
        "max_rel_P": float(np.max(np.abs(py.P - cpp.P) / (np.abs(py.P) + 1e-300) * (np.abs(py.P) > 1e-12))),
        "max_abs_innovation_m": float(np.max(np.abs(py.innovation[m] - cpp.innovation[m]))) if m.any() else 0.0,
        "max_rel_S": float(np.max(np.abs(py.S[m] - cpp.S[m]) / np.abs(py.S[m]).max())) if m.any() else 0.0,
    }


def crosscheck(inputs: EstimatorInputs, params: FilterConfig, binary: Path) -> dict[str, dict]:
    """Run every estimator in both languages on the same inputs and compare."""
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        export_inputs(inputs, params, d)
        for name, (fn, label) in ESTIMATORS.items():
            t0 = time.perf_counter()
            py = fn(inputs, params)
            py_us = (time.perf_counter() - t0) * 1e6
            cpp, cpp_us = run_cpp(binary, d, name, d / f"{name}.csv")
            assert cpp.label == label, (cpp.label, label)
            results[name] = {**compare(py, cpp), "python_replay_us": py_us, "cpp_replay_us": cpp_us}
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare C++ estimators with the Python reference.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--bias", type=float, default=0.0,
                    help="accelerometer bias magnitude, m/s^2, at 30 deg from east (default 0)")
    args = ap.parse_args(argv)

    binary = find_replay_binary()
    if binary is None:
        print("aerotrace_replay not found; build it with: cmake -S . -B build && cmake --build build",
              file=sys.stderr)
        return 2
    from aerotrace.experiments.bias_sweep import bias_vector

    cfg = load_config(args.config)
    cfg = dataclasses.replace(cfg, imu=dataclasses.replace(cfg.imu, bias=bias_vector(args.bias, 30.0)))
    scenario = build_scenario(cfg)
    results = crosscheck(scenario.inputs, load_filter_config(args.config), binary)
    print(f"C++ vs Python, {args.config.name}, seed {cfg.seed}, bias {args.bias:g} m/s², "
          f"{scenario.inputs.imu.t_ns.size} steps")
    for name, r in results.items():
        print(f"  {name}")
        for k, v in r.items():
            print(f"    {k:<26}{v if isinstance(v, bool) else f'{v:.3e}'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
