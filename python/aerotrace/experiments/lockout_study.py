"""Gate-lockout study: can a fix stop lockout without losing outlier protection?

Background: the innovation-gated filter occasionally *locks out* - early in a
run a few outliers slip through, the velocity estimate goes wrong while the
filter stays confident, the error then grows faster than the gate widens,
and every later good fix is rejected. This compares two remedies against
the plain and gated filters:

* **Gated KF + recovery (N)** - after N consecutive fixes fail the gate,
  reset the covariance to its start-up value and apply the fix.
* **Huber KF** - no hard gate; surprising fixes are down-weighted, never
  ignored.

Two parts, same filters, same seeds:

1. **Stress test** (does it escape?). Each run gets a deliberate *burst* of
   outliers - the same offset on several consecutive fixes, early in the run
   (see ``simulation/stress.py``). A short burst triggers lockout in the
   plain gate; a long burst (longer than N) checks that recovery does not
   make things worse when the "consistent" fixes really are bad.
2. **Normal conditions** (did we lose protection?). The independent-outlier
   sweep from ``outlier_sweep`` at several outlier rates and sizes.

Definitions (choices, documented in ``docs/experiments.md``):

* **locked out** - position error at the end of the run > ``LOCKOUT_M``.
* **recovery time** - time from the last burst fix until the error falls
  below ``RECOVERED_M`` for the rest of the run (0 if it never exceeds it).

Usage::

    python -m aerotrace.experiments.lockout_study --trials 200
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
from pathlib import Path

import numpy as np

from aerotrace.config import FilterConfig, ScenarioConfig, load_config, load_filter_config
from aerotrace.estimation import (
    run_gated_kalman_filter,
    run_huber_kalman_filter,
    run_kalman_filter,
    run_recovery_kalman_filter,
)
from aerotrace.evaluation import nees, position_errors
from aerotrace.experiments.outlier_sweep import FilterFn, format_sweep, run_outlier_sweep
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance, _summary
from aerotrace.simulation import build_scenario
from aerotrace.simulation.stress import add_outlier_burst

LOCKOUT_M = 10.0
RECOVERED_M = 5.0
RECOVERY_NS = (3, 5, 10)


def make_filters(recovery_ns: tuple[int, ...] = RECOVERY_NS) -> dict[str, FilterFn]:
    filters: dict[str, FilterFn] = {"Plain KF": run_kalman_filter, "Gated KF": run_gated_kalman_filter}
    for n in recovery_ns:
        filters[f"Gated KF + recovery (N={n})"] = functools.partial(run_recovery_kalman_filter, recovery_after=n)
    filters["Huber KF"] = run_huber_kalman_filter
    return filters


def run_stress(
    scenario_cfg: ScenarioConfig,
    filter_cfg: FilterConfig,
    filters: dict[str, FilterFn],
    trials: int,
    start_s: float,
    count: int,
    magnitude_m: float,
) -> dict:
    rows: dict[str, list[dict]] = {f: [] for f in filters}
    for i in range(trials):
        s = add_outlier_burst(
            build_scenario(dataclasses.replace(scenario_cfg, seed=scenario_cfg.seed + i)),
            start_s, count, magnitude_m)
        t = s.truth.t_ns / 1e9
        burst_t = s.all_fixes.t_ns[s.fix_is_outlier] / 1e9
        after = t > burst_t.max()
        for name, fn in filters.items():
            h = fn(s.inputs, filter_cfg)
            e = position_errors(s.truth, h)
            bad = np.flatnonzero(after & (e > RECOVERED_M))
            if e[-1] > RECOVERED_M:
                rec_t = float("nan")  # never recovered
            elif bad.size == 0:
                rec_t = 0.0
            else:
                rec_t = float(t[bad[-1] + 1] - burst_t.max())
            rows[name].append({
                "rmse_m": float(np.sqrt(np.mean(e**2))),
                "max_error_m": float(e.max()),
                "endpoint_error_m": float(e[-1]),
                "mean_nees": float(nees(s.truth, h).mean()),
                "locked_out": bool(e[-1] > LOCKOUT_M),
                "recovery_time_s": rec_t,
                "recoveries": int(h.recovered.sum()),
            })
    out = {}
    for name, r in rows.items():
        rec = np.array([x["recovery_time_s"] for x in r])
        out[name] = {
            **{k: _summary([x[k] for x in r]) for k in ("rmse_m", "max_error_m", "endpoint_error_m", "mean_nees")},
            "lockout_rate": float(np.mean([x["locked_out"] for x in r])),
            "recovered_rate": float(np.mean(~np.isnan(rec))),
            # Over recovered runs only; recovered_rate says how many that is.
            "recovery_time_s": _summary(rec[~np.isnan(rec)].tolist()) if np.any(~np.isnan(rec)) else None,
            "recoveries_per_run": float(np.mean([x["recoveries"] for x in r])),
        }
    return {"start_s": start_s, "count": count, "magnitude_m": magnitude_m, "trials": trials,
            "seeds": [scenario_cfg.seed, scenario_cfg.seed + trials - 1], "estimators": out}


def stress_example(scenario_cfg: ScenarioConfig, filter_cfg: FilterConfig, filters: dict[str, FilterFn],
                   start_s: float, count: int, magnitude_m: float, max_seeds: int = 200) -> dict:
    """First seed where the plain gate locks out: every filter's error vs time (illustration)."""
    for i in range(max_seeds):
        s = add_outlier_burst(
            build_scenario(dataclasses.replace(scenario_cfg, seed=scenario_cfg.seed + i)),
            start_s, count, magnitude_m)
        hs = {name: fn(s.inputs, filter_cfg) for name, fn in filters.items()}
        if position_errors(s.truth, hs["Gated KF"])[-1] > LOCKOUT_M:
            break
    out: dict = {"t_ns": s.truth.t_ns, "seed": s.seed,
                 "burst_t_ns": s.all_fixes.t_ns[s.fix_is_outlier],
                 "errors": {n: position_errors(s.truth, h) for n, h in hs.items()},
                 "recovered_t_ns": {n: h.t_ns[h.recovered] for n, h in hs.items()}}
    return out


def format_stress(res: dict) -> str:
    lines = [f"Stress: burst of {res['count']} fixes offset {res['magnitude_m']:g} m from t = "
             f"{res['start_s']:g} s, {res['trials']} seeds (synthetic). locked out = final error > "
             f"{LOCKOUT_M:g} m; recovered = error stays < {RECOVERED_M:g} m",
             f"{'filter':<30}{'locked out':>11}{'recovered':>10}{'rec. time med/p95 s':>21}"
             f"{'RMSE med':>10}{'RMSE p95':>10}{'RMSE max':>10}{'NEES mean':>11}{'resets/run':>11}"]
    for name, k in res["estimators"].items():
        rt = k["recovery_time_s"]
        rt_txt = f"{rt['median']:.0f} / {rt['p95']:.0f}" if rt else "n/a"
        lines.append(f"{name:<30}{100 * k['lockout_rate']:>10.1f}%{100 * k['recovered_rate']:>9.1f}%"
                     f"{rt_txt:>21}{k['rmse_m']['median']:>10.2f}{k['rmse_m']['p95']:>10.2f}"
                     f"{k['rmse_m']['max']:>10.1f}{k['mean_nees']['mean']:>11.1f}{k['recoveries_per_run']:>11.2f}")
    return "\n".join(lines)


def format_normal_compact(result: dict) -> str:
    std = result["levels"][0]["outlier_std_m"]
    lines = [f"Normal conditions: independent outliers, std {std:g} m, {result['trials']} seeds per level",
             f"{'filter':<30}{'p':>6}{'RMSE med':>10}{'RMSE p95':>10}{'RMSE max':>10}{'NEES':>8}"
             f"{'w outl.':>9}{'w good':>8}{'resets/run':>11}"]
    for name in result["levels"][0]["estimators"]:
        for lv in result["levels"]:
            k = lv["estimators"][name]
            wo = k["mean_weight_outliers"]
            lines.append(f"{name:<30}{lv['outlier_prob']:>6g}{k['rmse_m']['median']:>10.2f}"
                         f"{k['rmse_m']['p95']:>10.2f}{k['rmse_m']['max']:>10.1f}{k['mean_nees']['mean']:>8.2f}"
                         f"{'n/a' if np.isnan(wo) else f'{wo:.3f}':>9}{k['mean_weight_good']:>8.3f}"
                         f"{k['recoveries_per_run']:>11.3f}")
    lines.append("w outl. / w good = average weight given to outliers / good fixes (1 = full trust, 0 = ignored)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gate-lockout study: recovery vs Huber weighting.")
    ap.add_argument("--stress-config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    ap.add_argument("--normal-config", type=Path, default=REPO_ROOT / "configs" / "synthetic_outage.yaml")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--burst-start", type=float, default=5.0, help="s (default 5)")
    ap.add_argument("--burst-counts", type=int, nargs="+", default=[5, 10],
                    help="burst lengths in fixes (default 5 10)")
    ap.add_argument("--burst-magnitude", type=float, default=8.0, help="m (default 8, an assumption)")
    ap.add_argument("--prob", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    ap.add_argument("--outlier-std", type=float, nargs="+", default=[20.0, 8.0])
    ap.add_argument("--skip-normal", action="store_true", help="stress test only (faster)")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "lockout_study")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    if args.trials < 1 or min(args.burst_counts) < 1:
        ap.error("--trials and --burst-counts must be >= 1")

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    filters = make_filters()
    stress_cfg, stress_fc = load_config(args.stress_config), load_filter_config(args.stress_config)

    stress = []
    for count in args.burst_counts:
        res = run_stress(stress_cfg, stress_fc, filters, args.trials, args.burst_start, count, args.burst_magnitude)
        print(format_stress(res), "\n")
        stress.append(res)
    doc = {"lockout_m": LOCKOUT_M, "recovered_m": RECOVERED_M, "cases": stress,
           "provenance": _provenance(args.stress_config, stress_cfg.seed),
           "filter": dataclasses.asdict(stress_fc)}
    (out / "stress.json").write_text(json.dumps(doc, indent=2))
    example = stress_example(stress_cfg, stress_fc, filters, args.burst_start,
                             args.burst_counts[0], args.burst_magnitude)

    normal = []
    if not args.skip_normal:
        normal_cfg, normal_fc = load_config(args.normal_config), load_filter_config(args.normal_config)
        for std in args.outlier_std:
            res = run_outlier_sweep(normal_cfg, normal_fc, sorted(args.prob), std, args.trials, filters)
            res["provenance"] = _provenance(args.normal_config, normal_cfg.seed)
            res["filter"] = dataclasses.asdict(normal_fc)
            (out / f"normal_std{std:g}.json").write_text(json.dumps(res, indent=2))
            print(format_normal_compact(res), "\n")
            normal.append(res)

    if not args.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.lockout_plots import plot_lockout_example, plot_normal, plot_stress

        figs = [("lockout_stress.png", plot_stress(stress)), ("lockout_example.png", plot_lockout_example(example))]
        if normal:
            figs.append(("lockout_normal.png", plot_normal(normal)))
        for name, fig in figs:
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            print(f"wrote {out / name}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
