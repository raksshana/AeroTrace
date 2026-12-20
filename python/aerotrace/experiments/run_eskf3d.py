"""3D error-state Kalman filter vs. IMU-only strapdown, over many seeds.

Usage::

    python -m aerotrace.experiments.run_eskf3d --config configs/sim3d_default.yaml --trials 50
    python -m aerotrace.experiments.run_eskf3d --config configs/sim3d_bias_outage.yaml --trials 50

Reported per seed, then summarized across seeds (same seeds for both
estimators):

* position RMSE over the run, and error at the end of the first outage;
* tilt and heading RMSE after a 20 s convergence period (tilt = angle
  between true and estimated "up"; heading = yaw difference);
* consistency: mean NEES (15-DOF full state, 9-DOF navigation states),
  95 % containment of the 3D position error, mean NIS of fixes (3 DOF);
* final bias-estimate errors.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from aerotrace.config3d import load_config3d, load_filter_config3d
from aerotrace.estimation.eskf3d import run_eskf
from aerotrace.estimation.strapdown import run_strapdown
from aerotrace.evaluation.metrics3d import error_state, heading_errors, nees3, position_errors3, tilt_errors
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance, _summary
from aerotrace.geometry import quat_conjugate, rotate
from aerotrace.simulation.outages import outage_mask
from aerotrace.simulation.scenario3d import build_scenario3d

CHI2_3DOF_95 = 7.814727903251178  # chi^2 quantile, 3 DOF, p = 0.95
CONVERGE_S = 20.0


def attitude_sigmas(h) -> tuple[np.ndarray, np.ndarray]:
    """Filter-predicted 1-sigma tilt and heading (rad) from the attitude block of P.

    With ``u`` = world-up seen from the body, heading variance is ``u^T P_th u``
    and tilt variance is the rest of the trace (small-angle).
    """
    u = rotate(quat_conjugate(h.orientation), np.array([0.0, 0.0, 1.0]))
    Pth = h.P[:, 6:9, 6:9]
    head = np.einsum("ni,nij,nj->n", u, Pth, u)
    tilt = np.trace(Pth, axis1=1, axis2=2) - head
    return np.sqrt(np.maximum(tilt, 0.0)), np.sqrt(np.maximum(head, 0.0))


def run(cfg, fc, trials: int) -> tuple[dict, dict]:
    rows: list[dict] = []
    series = {k: [] for k in ("pos_err", "pos_sd", "tilt", "tilt_sd", "head", "head_sd", "nees", "dr_err")}
    example = None
    for i in range(trials):
        s = build_scenario3d(dataclasses.replace(cfg, seed=cfg.seed + i))
        h, dr = run_eskf(s.inputs, fc), run_strapdown(s.inputs)
        tr = s.truth
        t = tr.t_ns / 1e9
        e = position_errors3(tr, h)
        tilt, head = tilt_errors(tr, h), np.abs(heading_errors(tr, h))
        tsd, hsd = attitude_sigmas(h)
        ne = nees3(tr, h)
        es = error_state(tr, h)
        pos_nees = nees3(tr, h, slice(0, 3))
        conv = t >= CONVERGE_S
        row = {
            "pos_rmse_m": float(np.sqrt(np.mean(e**2))),
            "vel_rmse_m_s": float(np.sqrt(np.mean(np.sum(es[:, 3:6] ** 2, axis=1)))),
            "tilt_rmse_deg": float(np.degrees(np.sqrt(np.mean(tilt[conv] ** 2)))),
            "heading_rmse_deg": float(np.degrees(np.sqrt(np.mean(head[conv] ** 2)))),
            "mean_nees15": float(ne.mean()),
            "mean_nees9": float(nees3(tr, h, slice(0, 9)).mean()),
            "pos_containment_95": float(np.mean(pos_nees <= CHI2_3DOF_95)),
            "mean_nis": float(np.nanmean(h.nis[h.updated])),
            "final_accel_bias_err": float(np.linalg.norm(es[-1, 9:12])),
            "final_gyro_bias_err_deg_s": float(np.degrees(np.linalg.norm(es[-1, 12:15]))),
            "strapdown_final_err_m": float(position_errors3(tr, dr)[-1]),
        }
        if cfg.outages_s:
            k = np.flatnonzero(outage_mask(tr.t_ns, [cfg.outages_s[0]]))[-1]
            row["pos_err_outage_end_m"] = float(e[k])
            row["pos_sd_outage_end_m"] = float(np.sqrt(np.trace(h.P[k, 0:3, 0:3])))
        rows.append(row)
        for key, val in (("pos_err", e), ("pos_sd", np.sqrt(np.trace(h.P[:, 0:3, 0:3], axis1=1, axis2=2))),
                         ("tilt", tilt), ("tilt_sd", tsd), ("head", head), ("head_sd", hsd), ("nees", ne),
                         ("dr_err", position_errors3(tr, dr))):
            series[key].append(val[::10])  # 20 Hz is plenty for plots
        if example is None:
            example = {"t": t[::10], "ba_true": tr.accel_bias[::10], "bg_true": tr.gyro_bias[::10],
                       "ba": h.accel_bias[::10], "bg": h.gyro_bias[::10],
                       "ba_sd": np.sqrt(np.diagonal(h.P[::10, 9:12, 9:12], axis1=1, axis2=2)),
                       "bg_sd": np.sqrt(np.diagonal(h.P[::10, 12:15, 12:15], axis1=1, axis2=2))}
    summary = {k: _summary([r[k] for r in rows]) for k in rows[0]}
    plot_data = {"t": t[::10], **{k: np.array(v) for k, v in series.items()}, "example": example,
                 "outages_s": [list(w) for w in cfg.outages_s], "trials": trials}
    return summary, plot_data


def format_summary(summary: dict, trials: int, name: str) -> str:
    lines = [f"3D ESKF, {name}, {trials} seeds (synthetic): median [5th, 95th pct] across seeds"]
    labels = {
        "pos_rmse_m": "position RMSE (m)", "vel_rmse_m_s": "velocity RMSE (m/s)",
        "tilt_rmse_deg": f"tilt RMSE after {CONVERGE_S:g} s (deg)",
        "heading_rmse_deg": f"heading RMSE after {CONVERGE_S:g} s (deg)",
        "mean_nees15": "mean NEES, full 15-state (honest 15)", "mean_nees9": "mean NEES, pos/vel/att (honest 9)",
        "pos_containment_95": "3D position inside 95% region (honest 0.95)", "mean_nis": "mean NIS (honest 3)",
        "pos_err_outage_end_m": "position error at outage end (m)",
        "pos_sd_outage_end_m": "filter's own position sigma at outage end (m)",
        "final_accel_bias_err": "final accel-bias error (m/s^2)",
        "final_gyro_bias_err_deg_s": "final gyro-bias error (deg/s)",
        "strapdown_final_err_m": "IMU-only strapdown: final error (m)",
    }
    for k, lab in labels.items():
        if k in summary:
            v = summary[k]
            lines.append(f"  {lab:<48} {v['median']:>9.3f}  [{v['p05']:.3f}, {v['p95']:.3f}]   mean {v['mean']:.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="3D ESKF vs strapdown over many seeds.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--output", type=Path, default=None, help="default: results/eskf3d_<config name>")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    if args.trials < 1:
        ap.error("--trials must be >= 1")
    cfg, fc = load_config3d(args.config), load_filter_config3d(args.config)
    out = args.output or (REPO_ROOT / "results" / f"eskf3d_{args.config.stem}")
    out.mkdir(parents=True, exist_ok=True)

    summary, plot_data = run(cfg, fc, args.trials)
    doc = {"trials": args.trials, "seeds": [cfg.seed, cfg.seed + args.trials - 1], "converge_s": CONVERGE_S,
           "summary": summary, "filter": dataclasses.asdict(fc),
           "provenance": _provenance(args.config, cfg.seed)}
    (out / "summary.json").write_text(json.dumps(doc, indent=2))
    print(format_summary(summary, args.trials, args.config.stem))

    if not args.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.eskf3d_plots import plot_bias_example, plot_eskf_summary

        figs = [("eskf3d_summary.png", plot_eskf_summary(plot_data, args.config.stem))]
        if np.any(plot_data["example"]["bg_true"]) or np.any(plot_data["example"]["ba_true"]):
            figs.append(("eskf3d_biases.png", plot_bias_example(plot_data["example"])))
        for name, fig in figs:
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            print(f"wrote {out / name}")
    print(f"wrote {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
