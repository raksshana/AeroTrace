"""Position-fix outlier sweep: plain Kalman filter vs. innovation-gated filter.

Each position fix independently becomes an outlier with probability ``p``,
gaining an extra zero-mean Gaussian error of per-axis std ``sigma_o`` (a
labelled stand-in for gross GNSS errors such as multipath). Two filters see
identical data:

* **Plain KF** - applies every available fix.
* **Gated KF** - rejects a fix when its normalized innovation squared
  ``NIS = y^T S^-1 y`` exceeds the chi^2_2 quantile at
  ``innovation_gate_prob`` (default 0.999 -> 13.8).

Neither filter is told which fixes are outliers. The outlier flags are used
only afterwards, to score detection.

Usage::

    python -m aerotrace.experiments.outlier_sweep --config configs/synthetic_outage.yaml \
        --prob 0 0.05 0.1 0.2 --outlier-std 20 --trials 200

Design notes:

* Same seeds at every level. Outlier draws come from their own RNG stream and
  do not depend on ``p``, so the outliers at a lower ``p`` are a subset of
  those at a higher ``p``; noise and everything else are identical.
* Detection scoring uses only fixes the filter actually received (outage
  fixes never reach it).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from collections.abc import Callable

import numpy as np

from aerotrace.config import FilterConfig, ScenarioConfig, load_config, load_filter_config
from aerotrace.estimation import run_gated_kalman_filter, run_kalman_filter
from aerotrace.estimation.linear_kf import chi2_2dof_quantile
from aerotrace.evaluation import CHI2_2DOF_95, nees, position_errors, position_nees
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance, _summary
from aerotrace.simulation import build_scenario, outage_mask
from aerotrace.types import EstimateHistory, EstimatorInputs

FILTERS = ("Plain KF", "Gated KF")
FilterFn = Callable[[EstimatorInputs, FilterConfig], EstimateHistory]
DEFAULT_FILTERS: dict[str, FilterFn] = {"Plain KF": run_kalman_filter, "Gated KF": run_gated_kalman_filter}


def _scenario(cfg: ScenarioConfig, seed: int, prob: float, outlier_std: float):
    return build_scenario(dataclasses.replace(
        cfg, seed=seed,
        position_fix=dataclasses.replace(cfg.position_fix, outlier_prob=prob, outlier_std=outlier_std),
    ))


def run_outlier_sweep(
    scenario_cfg: ScenarioConfig,
    filter_cfg: FilterConfig,
    probs: list[float],
    outlier_std: float,
    trials: int,
    filters: dict[str, FilterFn] | None = None,
) -> dict:
    """Run every filter on the same seeds at every outlier probability.

    ``filters`` maps display name -> estimator (default: plain and gated KF).
    """
    filters = DEFAULT_FILTERS if filters is None else filters
    windows = scenario_cfg.outages_s
    levels = []
    for prob in probs:
        rows: dict[str, list[dict]] = {f: [] for f in filters}
        for i in range(trials):
            s = _scenario(scenario_cfg, scenario_cfg.seed + i, prob, outlier_std)
            in_out = outage_mask(s.truth.t_ns, windows)
            # Outlier flags of the fixes the filter actually receives.
            is_out = s.fix_is_outlier[s.fix_available]
            fix_rows = np.searchsorted(s.truth.t_ns, s.inputs.fixes.t_ns)
            for name, fn in filters.items():
                h = fn(s.inputs, filter_cfg)
                e = position_errors(s.truth, h)
                ne = nees(s.truth, h)
                pne = position_nees(s.truth, h)
                applied = h.updated[fix_rows]
                nis_fix = h.nis[fix_rows]
                row = {
                    "rmse_m": float(np.sqrt(np.mean(e**2))),
                    "rmse_nominal_m": float(np.sqrt(np.mean(e[~in_out] ** 2))),
                    "max_error_m": float(e.max()),
                    "endpoint_error_m": float(e[-1]),
                    "mean_nees": float(ne.mean()),
                    "containment_95": float(np.mean(pne <= CHI2_2DOF_95)),
                    # NIS of *good* fixes the filter applied: needs no truth to
                    # compute in practice; ~2 when the filter is honest.
                    "mean_nis_good_applied": float(np.nanmean(nis_fix[applied & ~is_out]))
                    if np.any(applied & ~is_out) else float("nan"),
                    "n_outliers_received": int(is_out.sum()),
                    "outliers_applied": int((applied & is_out).sum()),
                    "good_fixes_rejected": int((~applied & ~is_out).sum()),
                    "n_good_received": int((~is_out).sum()),
                    # Weight per received fix: 1 applied, 0 rejected, (0, 1) soft.
                    "n_weight_out_sum": float(h.weight[fix_rows][is_out].sum()),
                    "n_weight_good_sum": float(h.weight[fix_rows][~is_out].sum()),
                    "n_recoveries": int(h.recovered.sum()),
                }
                if windows:
                    k_in = np.flatnonzero(outage_mask(s.truth.t_ns, [windows[0]]))
                    row["rmse_outage_m"] = float(np.sqrt(np.mean(e[in_out] ** 2)))
                    row["error_at_outage_end_m"] = float(e[k_in[-1]])
                    # First *good* fix after the outage: was it applied? Checks that
                    # the gate widens with the grown uncertainty instead of locking
                    # out good fixes (rejecting an outlier there would be correct).
                    after = np.flatnonzero((s.inputs.fixes.t_ns > s.truth.t_ns[k_in[-1]]) & ~is_out)
                    if after.size:
                        row["first_good_fix_after_outage_applied"] = float(applied[after[0]])
                rows[name].append(row)

        level = {"outlier_prob": prob, "outlier_std_m": outlier_std, "estimators": {}}
        for name in filters:
            r = rows[name]
            keys = [k for k in r[0] if not k.startswith(("n_", "outliers_", "good_"))]
            stats = {k: _summary([x[k] for x in r]) for k in keys}
            n_out = sum(x["n_outliers_received"] for x in r)
            n_good = sum(x["n_good_received"] for x in r)
            stats["outliers_received_total"] = n_out
            stats["detection_rate"] = (
                1.0 - sum(x["outliers_applied"] for x in r) / n_out if n_out else float("nan"))
            stats["false_rejection_rate"] = sum(x["good_fixes_rejected"] for x in r) / n_good
            # Average trust given to outliers / good fixes (1 = full, 0 = ignored).
            # For hard-gated filters, 1 - detection_rate equals the outlier value.
            stats["mean_weight_outliers"] = (
                sum(x["n_weight_out_sum"] for x in r) / n_out if n_out else float("nan"))
            stats["mean_weight_good"] = sum(x["n_weight_good_sum"] for x in r) / n_good
            stats["recoveries_per_run"] = sum(x["n_recoveries"] for x in r) / len(r)
            level["estimators"][name] = stats
        levels.append(level)

    return {
        "trials": trials,
        "seeds": [scenario_cfg.seed, scenario_cfg.seed + trials - 1],
        "outages_s": [list(w) for w in windows],
        "gate_prob": filter_cfg.innovation_gate_prob,
        "gate_threshold": chi2_2dof_quantile(filter_cfg.innovation_gate_prob),
        "levels": levels,
    }


def example_run(scenario_cfg: ScenarioConfig, filter_cfg: FilterConfig, prob: float,
                outlier_std: float) -> dict[str, np.ndarray]:
    """One seed, one level: per-step errors, NIS and outlier flags (illustration)."""
    s = _scenario(scenario_cfg, scenario_cfg.seed, prob, outlier_std)
    out: dict[str, np.ndarray] = {
        "t_ns": s.truth.t_ns, "fix_t_ns": s.inputs.fixes.t_ns,
        "fix_is_outlier": s.fix_is_outlier[s.fix_available],
        "outages_s": np.array(scenario_cfg.outages_s, dtype=float).reshape(-1, 2),
        "prob": np.array(prob), "outlier_std": np.array(outlier_std), "seed": np.array(s.seed),
        "gate_threshold": np.array(chi2_2dof_quantile(filter_cfg.innovation_gate_prob)),
    }
    for name, fn in (("plain", run_kalman_filter), ("gated", run_gated_kalman_filter)):
        h = fn(s.inputs, filter_cfg)
        out[f"{name}_error"] = position_errors(s.truth, h)
        out[f"{name}_nis"] = h.nis
        out[f"{name}_applied"] = h.updated
    return out


def format_sweep(result: dict) -> str:
    std = result["levels"][0]["outlier_std_m"]
    lines = [
        f"Outlier sweep, {result['trials']} seeds per level, outlier std {std:g} m per axis, "
        f"gate {result['gate_prob']} (NIS > {result['gate_threshold']:.2f}) (synthetic data)",
        "mean ± std across seeds; NEES honest = 4, NIS honest = 2",
    ]
    for name in result["levels"][0]["estimators"]:
        lines += ["", name,
                  f"{'p':>6}{'RMSE m':>14}{'max err m':>14}{'mean NEES':>14}{'in95%':>8}"
                  f"{'NIS good':>10}{'detected':>10}{'false rej':>11}{'1st good fix after outage':>27}"]
        for lv in result["levels"]:
            k = lv["estimators"][name]
            f = lambda key: f"{k[key]['mean']:.2f}±{k[key]['std']:.2f}"  # noqa: E731
            det = "n/a" if np.isnan(k["detection_rate"]) else f"{k['detection_rate']:.3f}"
            ff = k.get("first_good_fix_after_outage_applied")
            ff_txt = f"{ff['mean']:.3f} applied" if ff else "n/a"
            lines.append(
                f"{lv['outlier_prob']:>6g}{f('rmse_m'):>14}{f('max_error_m'):>14}{f('mean_nees'):>14}"
                f"{k['containment_95']['mean']:>8.3f}{k['mean_nis_good_applied']['mean']:>10.2f}"
                f"{det:>10}{k['false_rejection_rate']:>11.4f}"
                f"{ff_txt:>27}"
            )
    lines.append("detected = fraction of received outliers NOT applied; false rej = good fixes rejected.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Position-fix outlier sweep: plain vs gated KF.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--prob", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2],
                    help="outlier probabilities (default 0 0.05 0.1 0.2)")
    ap.add_argument("--outlier-std", type=float, default=20.0,
                    help="outlier error std per axis, m (default 20, an assumption)")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--output", type=Path, default=None,
                    help="default: results/outlier_sweep_std<value>")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    if args.trials < 1 or any(not 0 <= p <= 1 for p in args.prob) or args.outlier_std < 0:
        ap.error("--trials >= 1, probabilities in [0, 1], outlier std >= 0")

    scenario_cfg = load_config(args.config)
    filter_cfg = load_filter_config(args.config)
    out = args.output or (REPO_ROOT / "results" / f"outlier_sweep_std{args.outlier_std:g}")
    out.mkdir(parents=True, exist_ok=True)
    probs = sorted(args.prob)

    result = run_outlier_sweep(scenario_cfg, filter_cfg, probs, args.outlier_std, args.trials)
    result["provenance"] = _provenance(args.config, scenario_cfg.seed)
    result["filter"] = dataclasses.asdict(filter_cfg)
    (out / "sweep.json").write_text(json.dumps(result, indent=2))
    example = example_run(scenario_cfg, filter_cfg, max(probs), args.outlier_std)
    np.savez_compressed(out / "example.npz", **example)
    print(format_sweep(result))

    if not args.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.outlier_plots import plot_outlier_example, plot_outlier_summary

        for name, fig in (("outlier_summary.png", plot_outlier_summary(result)),
                          ("outlier_example.png", plot_outlier_example(example))):
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            print(f"wrote {out / name}")
    print(f"wrote {out / 'sweep.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
