"""3D gate-lockout study: innovation gating and lockout recovery in the ESKF.

Same design as the 2D ``lockout_study``:

1. **Stress test** (does it escape?): each seed gets a burst of position
   fixes sharing one horizontal offset (``simulation/stress3d.py``), on
   ``sim3d_default.yaml``.
2. **Normal conditions** (did we lose protection?): independent outliers at
   several rates and sizes on ``sim3d_bias_outage.yaml`` (IMU biases plus a
   30 s outage).

Filters (same seeds, same data): plain ESKF; gated ESKF (chi^2_3 gate at
0.999 -> 16.27); gated + recovery in "suspend" mode for N = 3, 5, 10; Huber
ESKF (no gate; fixes beyond k = sqrt(chi^2_3(0.95)) = 2.80 sigma are
down-weighted by k / sqrt(NIS)); and,
in the stress test only, gated + recovery that resets the full covariance
(the 2D-style reset, kept to document why it was not adopted in 3D).

Definitions as in 2D: *locked out* = final position error > 10 m;
*recovered* = error stays < 5 m after the burst until the end.

Seeds run in parallel worker processes; results are identical to a serial
run because each seed is independent and fully determined by its number.

Usage::

    python -m aerotrace.experiments.lockout_study3d --trials 100
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from aerotrace.config3d import FilterConfig3D, Scenario3DConfig, load_config3d, load_filter_config3d
from aerotrace.estimation.eskf3d import run_eskf
from aerotrace.estimation.linear_kf import chi2_3dof_quantile
from aerotrace.evaluation.metrics3d import nees3, position_errors3
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance, _summary
from aerotrace.simulation.outages import outage_mask
from aerotrace.simulation.scenario3d import build_scenario3d
from aerotrace.simulation.stress3d import add_outlier_burst3d

LOCKOUT_M = 10.0
RECOVERED_M = 5.0
CHI2_3DOF_95 = 7.814727903251178

# name -> run_eskf keyword arguments
NORMAL_FILTERS: dict[str, dict] = {
    "ESKF": {},
    "Gated ESKF": {"gate": True},
    "Gated ESKF + recovery (N=3, suspend gate)": {"gate": True, "recovery_after": 3, "recovery_mode": "suspend"},
    "Gated ESKF + recovery (N=5, suspend gate)": {"gate": True, "recovery_after": 5, "recovery_mode": "suspend"},
    "Gated ESKF + recovery (N=10, suspend gate)": {"gate": True, "recovery_after": 10, "recovery_mode": "suspend"},
    "Huber ESKF": {"huber": True},
}
STRESS_FILTERS: dict[str, dict] = {
    **NORMAL_FILTERS,
    "Gated ESKF + recovery (N=5, reset full P)": {"gate": True, "recovery_after": 5, "recovery_mode": "reset_full"},
}


def _run(inputs, fc: FilterConfig3D, kw: dict):
    if kw.get("huber"):
        return run_eskf(inputs, fc, label="Huber ESKF", huber_k=float(np.sqrt(chi2_3dof_quantile(fc.huber_prob))))
    return run_eskf(inputs, fc, **kw)


def _stress_seed(args: tuple) -> dict[str, dict]:
    cfg, fc, seed, start_s, count, mag = args
    s = add_outlier_burst3d(build_scenario3d(dataclasses.replace(cfg, seed=seed)), start_s, count, mag)
    t = s.truth.t_ns / 1e9
    burst_end = (s.all_fixes.t_ns[s.fix_is_outlier] / 1e9).max()
    after = t > burst_end
    out = {}
    for name, kw in STRESS_FILTERS.items():
        h = _run(s.inputs, fc, kw)
        e = position_errors3(s.truth, h)
        bad = np.flatnonzero(after & (e > RECOVERED_M))
        rec_t = float("nan") if e[-1] > RECOVERED_M else (0.0 if bad.size == 0 else float(t[bad[-1] + 1] - burst_end))
        out[name] = {"rmse_m": float(np.sqrt(np.mean(e**2))), "max_error_m": float(e.max()),
                     "endpoint_error_m": float(e[-1]), "mean_nees": float(nees3(s.truth, h).mean()),
                     "locked_out": bool(e[-1] > LOCKOUT_M), "recovery_time_s": rec_t,
                     "recoveries": int(h.recovered.sum())}
    return out


def _normal_seed(args: tuple) -> dict[str, dict]:
    cfg, fc, seed, prob, std = args
    c = dataclasses.replace(cfg, seed=seed,
                            position_fix=dataclasses.replace(cfg.position_fix, outlier_prob=prob, outlier_std=std))
    s = build_scenario3d(c)
    is_out = s.fix_is_outlier[s.fix_available]
    rows = np.searchsorted(s.truth.t_ns, s.inputs.fixes.t_ns)
    in_out = outage_mask(s.truth.t_ns, c.outages_s)
    out = {}
    for name, kw in NORMAL_FILTERS.items():
        h = _run(s.inputs, fc, kw)
        e = position_errors3(s.truth, h)
        applied = h.updated[rows]
        w = h.weight[rows]
        out[name] = {
            "rmse_m": float(np.sqrt(np.mean(e**2))),
            "rmse_nominal_m": float(np.sqrt(np.mean(e[~in_out] ** 2))),
            "max_error_m": float(e.max()),
            "mean_nees": float(nees3(s.truth, h).mean()),
            "containment_95": float(np.mean(nees3(s.truth, h, slice(0, 3)) <= CHI2_3DOF_95)),
            "n_out": int(is_out.sum()), "out_applied": int((applied & is_out).sum()),
            "out_weight": float(w[is_out].sum()), "good_weight": float(w[~is_out].sum()),
            "n_good": int((~is_out).sum()), "good_rejected": int((~applied & ~is_out).sum()),
            "recoveries": int(h.recovered.sum()),
        }
    return out


def _aggregate(per_seed: list[dict[str, dict]], names: list[str], stress: bool) -> dict:
    est = {}
    for name in names:
        r = [x[name] for x in per_seed]
        if stress:
            rec = np.array([x["recovery_time_s"] for x in r])
            ok = ~np.isnan(rec)
            est[name] = {
                **{k: _summary([x[k] for x in r]) for k in ("rmse_m", "max_error_m", "endpoint_error_m", "mean_nees")},
                "lockout_rate": float(np.mean([x["locked_out"] for x in r])),
                "recovered_rate": float(np.mean(ok)),
                "recovery_time_s": _summary(rec[ok].tolist()) if ok.any() else None,
                "recoveries_per_run": float(np.mean([x["recoveries"] for x in r])),
            }
        else:
            n_out, n_good = sum(x["n_out"] for x in r), sum(x["n_good"] for x in r)
            w_out = sum(x["out_weight"] for x in r) / n_out if n_out else float("nan")
            est[name] = {
                **{k: _summary([x[k] for x in r]) for k in ("rmse_m", "rmse_nominal_m", "max_error_m",
                                                             "mean_nees", "containment_95")},
                "detection_rate": (1.0 - sum(x["out_applied"] for x in r) / n_out) if n_out else float("nan"),
                "mean_weight_outliers": w_out,  # hard gate: fraction applied; Huber: mean weight
                "mean_weight_good": sum(x["good_weight"] for x in r) / n_good,
                "false_rejection_rate": sum(x["good_rejected"] for x in r) / n_good,
                "recoveries_per_run": float(np.mean([x["recoveries"] for x in r])),
            }
    return est


def run_stress(cfg: Scenario3DConfig, fc: FilterConfig3D, trials: int, start_s: float, count: int,
               magnitude_m: float, workers: int) -> dict:
    jobs = [(cfg, fc, cfg.seed + i, start_s, count, magnitude_m) for i in range(trials)]
    with ProcessPoolExecutor(workers) as ex:
        per_seed = list(ex.map(_stress_seed, jobs))
    return {"start_s": start_s, "count": count, "magnitude_m": magnitude_m, "trials": trials,
            "seeds": [cfg.seed, cfg.seed + trials - 1],
            "estimators": _aggregate(per_seed, list(STRESS_FILTERS), stress=True)}


def run_normal(cfg: Scenario3DConfig, fc: FilterConfig3D, trials: int, probs: list[float], std: float,
               workers: int) -> dict:
    levels = []
    with ProcessPoolExecutor(workers) as ex:
        for prob in probs:
            per_seed = list(ex.map(_normal_seed, [(cfg, fc, cfg.seed + i, prob, std) for i in range(trials)]))
            levels.append({"outlier_prob": prob, "outlier_std_m": std,
                           "estimators": _aggregate(per_seed, list(NORMAL_FILTERS), stress=False)})
    return {"trials": trials, "seeds": [cfg.seed, cfg.seed + trials - 1], "outages_s": [list(w) for w in cfg.outages_s],
            "gate_prob": fc.innovation_gate_prob, "levels": levels}


def format_stress(res: dict) -> str:
    lines = [f"3D stress: burst of {res['count']} fixes, {res['magnitude_m']:g} m horizontal offset, from t = "
             f"{res['start_s']:g} s, {res['trials']} seeds. locked = final error > {LOCKOUT_M:g} m",
             f"{'filter':<44}{'locked':>8}{'recovered':>10}{'rec. t med/p95':>16}{'RMSE med':>10}{'p95':>8}"
             f"{'max':>8}{'NEES':>8}{'forced/run':>11}"]
    for name, k in res["estimators"].items():
        rt = k["recovery_time_s"]
        rtt = f"{rt['median']:.0f} / {rt['p95']:.0f}" if rt else "n/a"
        lines.append(f"{name:<44}{100 * k['lockout_rate']:>7.1f}%{100 * k['recovered_rate']:>9.1f}%{rtt:>16}"
                     f"{k['rmse_m']['median']:>10.2f}{k['rmse_m']['p95']:>8.2f}{k['rmse_m']['max']:>8.1f}"
                     f"{k['mean_nees']['mean']:>8.1f}{k['recoveries_per_run']:>11.2f}")
    return "\n".join(lines)


def format_normal(res: dict) -> str:
    std = res["levels"][0]["outlier_std_m"]
    lines = [f"3D normal conditions: independent outliers std {std:g} m, biases + 30 s outage, {res['trials']} seeds",
             f"{'filter':<44}{'p':>6}{'RMSE med':>10}{'p95':>8}{'max':>8}{'NEES':>8}{'in95':>7}"
             f"{'outl. w':>8}{'good w':>8}{'good rej.':>10}{'forced/run':>11}"]
    for name in res["levels"][0]["estimators"]:
        for lv in res["levels"]:
            k = lv["estimators"][name]
            w = k["mean_weight_outliers"]
            lines.append(f"{name:<44}{lv['outlier_prob']:>6g}{k['rmse_m']['median']:>10.2f}{k['rmse_m']['p95']:>8.2f}"
                         f"{k['rmse_m']['max']:>8.1f}{k['mean_nees']['mean']:>8.2f}{k['containment_95']['mean']:>7.3f}"
                         f"{'n/a' if np.isnan(w) else f'{w:.3f}':>8}{k['mean_weight_good']:>8.3f}"
                         f"{k['false_rejection_rate']:>10.4f}"
                         f"{k['recoveries_per_run']:>11.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="3D gate-lockout study (ESKF).")
    ap.add_argument("--stress-config", type=Path, default=REPO_ROOT / "configs" / "sim3d_default.yaml")
    ap.add_argument("--normal-config", type=Path, default=REPO_ROOT / "configs" / "sim3d_bias_outage.yaml")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--bursts", type=str, nargs="+", default=["5:5:12", "5:10:8", "20:5:8", "20:10:8"],
                    help="start_s:count:magnitude_m (default: 5:5:12 5:10:8 20:5:8 20:10:8)")
    ap.add_argument("--prob", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    ap.add_argument("--outlier-std", type=float, nargs="+", default=[20.0, 8.0])
    ap.add_argument("--skip-normal", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "lockout_study3d")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    if args.trials < 1 or args.workers < 1:
        ap.error("--trials and --workers must be >= 1")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    scfg, sfc = load_config3d(args.stress_config), load_filter_config3d(args.stress_config)
    stress = []
    for spec in args.bursts:
        start_s, count, mag = spec.split(":")
        res = run_stress(scfg, sfc, args.trials, float(start_s), int(count), float(mag), args.workers)
        print(format_stress(res), "\n", flush=True)
        stress.append(res)
    (out / "stress.json").write_text(json.dumps(
        {"lockout_m": LOCKOUT_M, "recovered_m": RECOVERED_M, "cases": stress,
         "filter": dataclasses.asdict(sfc), "provenance": _provenance(args.stress_config, scfg.seed)}, indent=2))

    normal = []
    if not args.skip_normal:
        ncfg, nfc = load_config3d(args.normal_config), load_filter_config3d(args.normal_config)
        for std in args.outlier_std:
            res = run_normal(ncfg, nfc, args.trials, sorted(args.prob), std, args.workers)
            res["provenance"] = _provenance(args.normal_config, ncfg.seed)
            res["filter"] = dataclasses.asdict(nfc)
            (out / f"normal_std{std:g}.json").write_text(json.dumps(res, indent=2))
            print(format_normal(res), "\n", flush=True)
            normal.append(res)

    if not args.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.lockout_plots import plot_normal, plot_stress

        figs = [("lockout3d_stress.png", plot_stress(
            stress, title=f"3D lockout stress test (ESKF), {args.trials} seeds per case (synthetic)"))]
        if normal:
            figs.append(("lockout3d_normal.png", plot_normal(
                normal, honest_nees=15.0,
                title=f"3D normal conditions (independent outliers, IMU biases, 30 s outage), {args.trials} seeds "
                      "per level (synthetic)")))
        for name, fig in figs:
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            print(f"wrote {out / name}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
