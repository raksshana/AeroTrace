"""End-to-end 2D experiment: simulate -> estimate -> evaluate -> plot.

Usage::

    python -m aerotrace.experiments.run_2d --config configs/synthetic_outage.yaml
    python -m aerotrace.experiments.run_2d --config configs/synthetic_outage.yaml --trials 100

Data flow and the information boundary::

    config --> build_scenario --> scenario.inputs --> run_dead_reckoning / run_kalman_filter
                     |                                          |
                     +--> scenario.truth ---------> evaluate (after estimation) --> metrics, plots

Outputs (in ``--output``, default ``results/<config name>/``):
    config.yaml       exact copy of the config used
    metrics.json      single-run metrics for the config's seed, plus provenance
    estimates.npz     estimator histories and truth, for later analysis
    trajectory.png, errors.png, innovations.png
    trials.json       (only with --trials N > 1) per-seed metrics and summary
                      statistics over seeds config.seed, config.seed+1, ...
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np

from aerotrace import __version__
from aerotrace.config import FilterConfig, ScenarioConfig, load_config, load_filter_config
from aerotrace.estimation import run_dead_reckoning, run_kalman_filter
from aerotrace.evaluation import EstimatorMetrics, evaluate_estimator, raw_fix_rmse
from aerotrace.simulation import build_scenario
from aerotrace.types import EstimateHistory, Scenario

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Core experiment
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class RunResult:
    scenario: Scenario
    estimates: tuple[EstimateHistory, ...]
    metrics: tuple[EstimatorMetrics, ...]
    raw_fix_rmse_m: float


def run_once(scenario_cfg: ScenarioConfig, filter_cfg: FilterConfig) -> RunResult:
    """Run both estimators on one scenario and evaluate them."""
    scenario = build_scenario(scenario_cfg)
    # Estimators see ONLY scenario.inputs.
    estimates = (
        run_dead_reckoning(scenario.inputs, filter_cfg),
        run_kalman_filter(scenario.inputs, filter_cfg),
    )
    # Evaluation happens strictly after estimation.
    metrics = tuple(
        evaluate_estimator(scenario.truth, est, scenario.outage_windows_s) for est in estimates
    )
    return RunResult(scenario, estimates, metrics, raw_fix_rmse(scenario.truth, scenario.inputs.fixes))


# ---------------------------------------------------------------------------
# Provenance and output helpers
# ---------------------------------------------------------------------------

def _git_revision() -> dict[str, object]:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        # Dirty = any modified tracked file, or any untracked file in a code/config
        # location (new code must count; unrelated untracked notes must not).
        tracked = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                 cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
        new_code = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--",
             "python", "configs", "tests", "pyproject.toml"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
        dirty = bool(tracked.strip() or new_code.strip())
        return {"commit": rev, "uncommitted_changes": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


def _provenance(config_path: Path, seed: int) -> dict[str, object]:
    return {
        "config": str(config_path),
        "seed": seed,
        "git": _git_revision(),
        "aerotrace": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": "synthetic (simulated truth, synthetic GNSS-like fixes; not real satellite data)",
    }


def _save_estimates(path: Path, result: RunResult) -> None:
    truth = result.scenario.truth
    arrays: dict[str, np.ndarray] = {
        "t_ns": truth.t_ns,
        "truth_position": truth.position,
        "truth_velocity": truth.velocity,
        "fix_t_ns": result.scenario.inputs.fixes.t_ns,
        "fix_position": result.scenario.inputs.fixes.position,
    }
    for est in result.estimates:
        key = est.label.lower().replace(" ", "_")
        arrays[f"{key}_x"] = est.x
        arrays[f"{key}_P"] = est.P
        arrays[f"{key}_updated"] = est.updated
        arrays[f"{key}_innovation"] = est.innovation
    np.savez_compressed(path, **arrays)


def _save_plots(out: Path, result: RunResult) -> list[Path]:
    import matplotlib.pyplot as plt

    from aerotrace.visualization import plot_errors, plot_innovations, plot_trajectories

    kf = next(e for e in result.estimates if e.label == "Kalman filter")
    figures = {
        "trajectory.png": plot_trajectories(result.scenario, result.estimates),
        "errors.png": plot_errors(result.scenario, result.estimates),
        "innovations.png": plot_innovations(kf, result.scenario.outage_windows_s),
    }
    paths = []
    for name, fig in figures.items():
        p = out / name
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths


def _summary(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "median": float(np.median(a)),
        "p05": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


_TRIAL_FIELDS = ("rmse_m", "rmse_nominal_m", "rmse_outage_m", "endpoint_error_m",
                 "max_error_m", "final_sigma_m", "mean_nees", "containment_95")


def run_trials(scenario_cfg: ScenarioConfig, filter_cfg: FilterConfig, n: int) -> dict:
    """Repeat the experiment over seeds seed, seed+1, ..., seed+n-1."""
    per_seed: list[dict] = []
    for i in range(n):
        cfg = dataclasses.replace(scenario_cfg, seed=scenario_cfg.seed + i)
        r = run_once(cfg, filter_cfg)
        per_seed.append({"seed": cfg.seed, "raw_fix_rmse_m": r.raw_fix_rmse_m,
                         "estimators": [m.to_dict() for m in r.metrics]})
    labels = [m["label"] for m in per_seed[0]["estimators"]]
    summary: dict[str, dict] = {}
    for j, label in enumerate(labels):
        rows = [s["estimators"][j] for s in per_seed]
        entry = {f: _summary([r[f] for r in rows]) for f in _TRIAL_FIELDS}
        n_out = len(rows[0]["outages"])
        for w in range(n_out):
            entry[f"outage_{w}_drift_m"] = _summary([r["outages"][w]["drift_m"] for r in rows])
            entry[f"outage_{w}_error_at_end_m"] = _summary([r["outages"][w]["error_at_end_m"] for r in rows])
        summary[label] = entry
    summary["raw_fixes"] = {"rmse_m": _summary([s["raw_fix_rmse_m"] for s in per_seed])}
    return {"seeds": [s["seed"] for s in per_seed], "summary": summary, "per_seed": per_seed}


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------

def _fmt(v: float) -> str:
    return "   n/a" if not np.isfinite(v) else f"{v:8.2f}"


def format_single(result: RunResult) -> str:
    lines = [
        f"Single run, seed {result.scenario.seed}  (synthetic data)",
        f"{'estimator':<16}{'RMSE':>9}{'nominal':>9}{'outage':>9}{'endpoint':>9}{'max':>9}"
        f"{'final σ':>9}{'NEES':>8}{'in95%':>7}",
    ]
    for m in result.metrics:
        lines.append(
            f"{m.label:<16}{_fmt(m.rmse_m)}{_fmt(m.rmse_nominal_m)}{_fmt(m.rmse_outage_m)}"
            f"{_fmt(m.endpoint_error_m)}{_fmt(m.max_error_m)}{_fmt(m.final_sigma_m)}"
            f"{m.mean_nees:8.2f}{m.containment_95:7.2f}"
        )
        for o in m.outages:
            lines.append(
                f"    outage [{o.start_s:g}, {o.end_s:g}) s: error {o.error_at_start_m:.2f} -> "
                f"{o.error_at_end_m:.2f} m (drift {o.drift_m:+.2f} m), reported σ at end {o.sigma_at_end_m:.2f} m"
            )
    lines.append(f"raw position fixes RMSE: {_fmt(result.raw_fix_rmse_m).strip()} m")
    lines.append("units: metres; NEES expected ≈ 4 and in95% ≈ 0.95 if consistent (single run = indicative)")
    return "\n".join(lines)


def format_trials(trials: dict) -> str:
    s = trials["summary"]
    lines = [f"Monte Carlo over {len(trials['seeds'])} seeds "
             f"({trials['seeds'][0]}..{trials['seeds'][-1]}): mean ± std [p95]"]
    for label, entry in s.items():
        if label == "raw_fixes":
            continue
        lines.append(f"  {label}")
        for key in ("rmse_m", "rmse_nominal_m", "rmse_outage_m", "endpoint_error_m",
                    "outage_0_drift_m", "outage_0_error_at_end_m", "mean_nees", "containment_95"):
            st = entry.get(key)
            if st and st.get("n"):
                lines.append(f"    {key:<26}{st['mean']:9.3f} ± {st['std']:7.3f}  [{st['p95']:.3f}]")
    rf = s["raw_fixes"]["rmse_m"]
    lines.append(f"  raw position fixes RMSE    {rf['mean']:9.3f} ± {rf['std']:7.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True, help="scenario YAML file")
    ap.add_argument("--output", type=Path, default=None,
                    help="output directory (default: results/<config name>)")
    ap.add_argument("--trials", type=int, default=1,
                    help="number of seeds for a Monte Carlo summary (default 1)")
    ap.add_argument("--no-plots", action="store_true", help="skip figure generation")
    args = ap.parse_args(argv)
    if args.trials < 1:
        ap.error("--trials must be >= 1")

    scenario_cfg = load_config(args.config)
    filter_cfg = load_filter_config(args.config)
    out = args.output or (REPO_ROOT / "results" / args.config.stem)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config, out / "config.yaml")

    result = run_once(scenario_cfg, filter_cfg)
    payload = {
        "provenance": _provenance(args.config, scenario_cfg.seed),
        "filter": dataclasses.asdict(filter_cfg),
        "raw_fix_rmse_m": result.raw_fix_rmse_m,
        "estimators": [m.to_dict() for m in result.metrics],
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2))
    _save_estimates(out / "estimates.npz", result)
    print(format_single(result))

    if not args.no_plots:
        for p in _save_plots(out, result):
            print(f"wrote {p}")

    if args.trials > 1:
        trials = run_trials(scenario_cfg, filter_cfg, args.trials)
        trials["provenance"] = _provenance(args.config, scenario_cfg.seed)
        (out / "trials.json").write_text(json.dumps(trials, indent=2))
        print(format_trials(trials))
        print(f"wrote {out / 'trials.json'}")

    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
