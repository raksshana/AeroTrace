"""Drifting-bias sweep: does the bias-estimating filter stay honest when the
accelerometer bias is not constant?

The simulated bias starts at a fixed value and drifts as a random walk with
intensity ``sigma_rw`` (m/s^2/sqrt(s)): after time T its spread is
``sigma_rw * sqrt(T)``. Three filters see identical data:

* **plain KF** - state [p, v]; no bias model at all.
* **bias KF, constant model** - state [p, v, b] with ``bias_rw_std = 0``: it
  assumes the bias never changes (the setting used in the constant-bias
  experiment).
* **bias KF, drift model** - same filter with ``bias_rw_std = sigma_rw``,
  i.e. it knows *how fast* the bias can wander (never its actual values).

Usage::

    python -m aerotrace.experiments.drift_sweep --config configs/synthetic_outage.yaml \
        --drift 0 0.001 0.003 0.01 --trials 200

Design notes:

* Same seeds at every drift level. The random-walk *steps* come from their
  own RNG stream and are scaled by ``sigma_rw``, so every level sees the same
  underlying walk shape, just stretched; the white noise and fixes are
  identical across levels.
* The drift-model filter is *matched* (its ``bias_rw_std`` equals the true
  intensity). That is the idealized best case for modeling drift; real
  intensities must be estimated, which is not tested here.
* Small modeling difference: the simulator holds the bias constant within
  each 10 ms IMU step and lets it jump between steps, while the filter's
  random-walk Q assumes continuous drift. At 100 Hz the difference is
  negligible (it is O(dt) per step).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from aerotrace.config import FilterConfig, ScenarioConfig, load_config, load_filter_config
from aerotrace.estimation import run_bias_kalman_filter, run_kalman_filter
from aerotrace.evaluation import CHI2_2DOF_95, nees, position_errors, position_nees, position_sigma
from aerotrace.experiments.bias_sweep import bias_vector
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance, _summary
from aerotrace.simulation import build_scenario, outage_mask

FILTERS = ("Plain KF", "Bias KF, constant model", "Bias KF, drift model")
_KEYS = {f: f.lower().replace(",", "").replace(" ", "_") for f in FILTERS}


def _run_filters(inputs, base: FilterConfig, drift: float):
    yield "Plain KF", run_kalman_filter(inputs, base)
    yield "Bias KF, constant model", run_bias_kalman_filter(
        inputs, dataclasses.replace(base, bias_rw_std=0.0))
    yield "Bias KF, drift model", run_bias_kalman_filter(
        inputs, dataclasses.replace(base, bias_rw_std=drift))


def run_drift_sweep(
    scenario_cfg: ScenarioConfig,
    filter_cfg: FilterConfig,
    drifts: list[float],
    initial_bias: float,
    direction_deg: float,
    trials: int,
) -> dict:
    """Run every drift level over seeds seed .. seed+trials-1."""
    if not scenario_cfg.outages_s:
        raise ValueError("the drift sweep needs at least one outage window in the config")
    out_start, out_end = scenario_cfg.outages_s[0]
    b0 = bias_vector(initial_bias, direction_deg)

    levels, ensemble, t_ns = [], {}, None
    for drift in drifts:
        rows = {f: [] for f in FILTERS}
        sums = {f: {"sq": None, "nees": None, "sigma": None} for f in FILTERS}
        for i in range(trials):
            cfg = dataclasses.replace(
                scenario_cfg, seed=scenario_cfg.seed + i,
                imu=dataclasses.replace(scenario_cfg.imu, bias=b0, bias_rw_std=drift),
            )
            s = build_scenario(cfg)
            if t_ns is None:
                t_ns = s.truth.t_ns
                in_out = outage_mask(t_ns, [(out_start, out_end)])
                k_in = np.flatnonzero(in_out)
                k0, k1 = k_in[0], k_in[-1]
            b_true = s.truth.accel_bias
            for name, est in _run_filters(s.inputs, filter_cfg, drift):
                e = position_errors(s.truth, est)
                ne = nees(s.truth, est)
                pne = position_nees(s.truth, est)
                acc = sums[name]
                acc["sq"] = e**2 if acc["sq"] is None else acc["sq"] + e**2
                acc["nees"] = ne if acc["nees"] is None else acc["nees"] + ne
                if acc["sigma"] is None:
                    acc["sigma"] = position_sigma(est)
                has_bias = est.x.shape[1] >= 6
                b_hat = est.x[:, 4:6] if has_bias else np.zeros_like(b_true)
                row = {
                    "rmse_nominal_m": float(np.sqrt(np.mean(e[~in_out] ** 2))),
                    "rmse_outage_m": float(np.sqrt(np.mean(e[in_out] ** 2))),
                    "error_at_outage_end_m": float(e[k1]),
                    "endpoint_error_m": float(e[-1]),
                    "bias_error_at_outage_start_mps2": float(np.linalg.norm(b_true[k0] - b_hat[k0])),
                    "bias_change_during_outage_mps2": float(np.linalg.norm(b_true[k1] - b_true[k0])),
                    "mean_nees_nominal": float(ne[~in_out].mean()),
                    "mean_nees_outage": float(ne[in_out].mean()),
                    "containment_95_outage": float(np.mean(pne[in_out] <= CHI2_2DOF_95)),
                }
                if has_bias:
                    # 2-DOF bias NEES at the outage start: expected 2 if the bias
                    # uncertainty the filter reports is honest.
                    eb = b_hat[k0] - b_true[k0]
                    row["bias_nees_at_outage_start"] = float(eb @ np.linalg.solve(est.P[k0, 4:6, 4:6], eb))
                rows[name].append(row)
        level = {"drift_mps2_per_sqrt_s": drift, "initial_bias_mps2": list(b0), "estimators": {}}
        for name in FILTERS:
            stats = {key: _summary([r[key] for r in rows[name]]) for key in rows[name][0]}
            stats["reported_sigma_at_outage_end_m"] = float(sums[name]["sigma"][k1])
            level["estimators"][name] = stats
            tag = f"d{drift:g}_{_KEYS[name]}"
            ensemble[f"{tag}_rms_error"] = np.sqrt(sums[name]["sq"] / trials)
            ensemble[f"{tag}_mean_nees"] = sums[name]["nees"] / trials
            ensemble[f"{tag}_sigma"] = sums[name]["sigma"]
        levels.append(level)

    ensemble["t_ns"] = t_ns
    return {
        "initial_bias_mps2": initial_bias,
        "bias_direction_deg": direction_deg,
        "trials": trials,
        "seeds": [scenario_cfg.seed, scenario_cfg.seed + trials - 1],
        "outage_s": [out_start, out_end],
        "levels": levels,
        "_ensemble": ensemble,
    }


def bias_tracking_example(
    scenario_cfg: ScenarioConfig, filter_cfg: FilterConfig, drift: float,
    initial_bias: float, direction_deg: float,
) -> dict[str, np.ndarray]:
    """One seed, one drift level: true bias and both bias filters' estimates (illustration)."""
    cfg = dataclasses.replace(
        scenario_cfg,
        imu=dataclasses.replace(scenario_cfg.imu, bias=bias_vector(initial_bias, direction_deg),
                                bias_rw_std=drift),
    )
    s = build_scenario(cfg)
    out = {"t_ns": s.truth.t_ns, "true_bias": s.truth.accel_bias, "drift": np.array(drift),
           "seed": np.array(cfg.seed)}
    for name, est in _run_filters(s.inputs, filter_cfg, drift):
        if est.x.shape[1] >= 6:
            out[f"{_KEYS[name]}_bias"] = est.x[:, 4:6]
            out[f"{_KEYS[name]}_bias_std"] = np.sqrt(np.diagonal(est.P[:, 4:6, 4:6], axis1=1, axis2=2))
    return out


def format_sweep(result: dict) -> str:
    T = result["outage_s"][1] - result["outage_s"][0]
    lines = [
        f"Drift sweep, {result['trials']} seeds per level, outage {result['outage_s']} s, "
        f"initial bias {result['initial_bias_mps2']:g} m/s² (synthetic data)",
        "mean ± std across seeds; NEES on [p, v] (honest = 4); bias NEES (honest = 2)",
    ]
    for name in FILTERS:
        lines += ["", name,
                  f"{'drift':>8}{'σ_rw·√T':>10}{'bias err@start':>16}{'err@out-end m':>17}"
                  f"{'σ@out-end m':>13}{'RMSE w/ fixes':>16}{'NEES outage':>20}"
                  f"{'in95% out':>11}{'bias NEES':>11}"]
        for lv in result["levels"]:
            k = lv["estimators"][name]
            f = lambda key: f"{k[key]['mean']:.2f}±{k[key]['std']:.2f}"  # noqa: E731
            bn = f"{k['bias_nees_at_outage_start']['mean']:.2f}" if "bias_nees_at_outage_start" in k else "n/a"
            d = lv["drift_mps2_per_sqrt_s"]
            lines.append(
                f"{d:>8g}{d * np.sqrt(T):>10.4f}{k['bias_error_at_outage_start_mps2']['mean']:>16.4f}"
                f"{f('error_at_outage_end_m'):>17}{k['reported_sigma_at_outage_end_m']:>13.2f}"
                f"{f('rmse_nominal_m'):>16}{f('mean_nees_outage'):>20}"
                f"{k['containment_95_outage']['mean']:>11.3f}{bn:>11}"
            )
    lines.append("drift in m/s²/√s; σ_rw·√T = typical bias change over the outage (m/s²).")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Drifting accelerometer-bias sweep.")
    ap.add_argument("--config", type=Path, required=True, help="scenario YAML (must contain an outage)")
    ap.add_argument("--drift", type=float, nargs="+", default=[0.0, 0.001, 0.003, 0.01],
                    help="bias random-walk intensities, m/s^2/sqrt(s) (default 0 0.001 0.003 0.01)")
    ap.add_argument("--initial-bias", type=float, default=0.02, help="initial bias magnitude, m/s^2")
    ap.add_argument("--direction-deg", type=float, default=30.0)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--output", type=Path, default=None, help="default: results/drift_sweep")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    if args.trials < 1 or any(d < 0 for d in args.drift) or args.initial_bias < 0:
        ap.error("--trials must be >= 1; drift and initial bias must be >= 0")

    scenario_cfg = load_config(args.config)
    filter_cfg = load_filter_config(args.config)
    out = args.output or (REPO_ROOT / "results" / "drift_sweep")
    out.mkdir(parents=True, exist_ok=True)
    drifts = sorted(args.drift)

    result = run_drift_sweep(scenario_cfg, filter_cfg, drifts, args.initial_bias,
                             args.direction_deg, args.trials)
    ensemble = result.pop("_ensemble")
    result["provenance"] = _provenance(args.config, scenario_cfg.seed)
    result["filter"] = dataclasses.asdict(filter_cfg)
    (out / "sweep.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / "ensemble.npz", **ensemble)
    example = bias_tracking_example(scenario_cfg, filter_cfg, drifts[-1], args.initial_bias,
                                    args.direction_deg)
    np.savez_compressed(out / "tracking_example.npz", **example)
    print(format_sweep(result))

    if not args.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.drift_plots import (
            plot_drift_comparison,
            plot_drift_summary,
            plot_drift_tracking,
        )

        for name, fig in (("drift_comparison.png", plot_drift_comparison(result, ensemble)),
                          ("drift_summary.png", plot_drift_summary(result)),
                          ("drift_tracking.png", plot_drift_tracking(example))):
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            print(f"wrote {out / name}")
    print(f"wrote {out / 'sweep.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
