"""ESKF on real EuRoC IMU data with synthetic position aiding.

Usage::

    python -m aerotrace.experiments.run_euroc --config configs/euroc_mh01.yaml --trials 50
    python -m aerotrace.experiments.run_euroc --config configs/euroc_mh01_outage.yaml --trials 50

The IMU is the same real recording in every trial. What changes per seed is
the synthetic part: the position-fix noise, the initial position error and
the heading-aid error (see ``datasets/euroc_scenario.py``).

**Noise tuning without the reference.** Datasheet noise densities describe a
sensor on a bench, not on a vibrating multirotor. The white-noise stds are
scaled by each factor in ``--scales``; for each, the mean NIS of the
position fixes is computed. NIS uses only what the filter sees, so it is
available in operation. The scale whose mean NIS is closest to its honest
value (3) is selected ("NIS-tuned"). NEES, which needs the reference, is
then reported for every scale to check whether the NIS choice is also honest
against the reference.

Metrics per seed (summarized across seeds): position RMSE and maximum, tilt
and heading RMSE (heading measured about world-vertical, see
``metrics3d.vertical_heading_errors``), mean NEES (9 states: position,
velocity, attitude; and all 15, where the bias reference is itself an
estimate), 95 % containment of position, mean NIS, final bias errors, error
and own sigma at the end of each outage, and IMU-only strapdown drift.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from aerotrace.config3d import FilterConfig3D
from aerotrace.datasets.euroc import EurocSequence, load_euroc
from aerotrace.datasets.euroc_scenario import EurocRunConfig, build_euroc_scenario, load_euroc_config
from aerotrace.estimation.eskf3d import run_eskf
from aerotrace.estimation.strapdown import run_strapdown
from aerotrace.evaluation.metrics3d import error_state, nees3, position_errors3, tilt_errors, vertical_heading_errors
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance, _summary
from aerotrace.experiments.run_eskf3d import attitude_sigmas
from aerotrace.simulation.outages import outage_mask

CHI2_3DOF_95 = 7.814727903251178
DEFAULT_SCALES = (1.0, 2.0, 4.0, 8.0, 16.0)
DECIMATE = 10  # 20 Hz series for plots


@lru_cache(maxsize=2)
def _sequence(path: str) -> EurocSequence:
    return load_euroc(path)


def scaled(fc: FilterConfig3D, k: float) -> FilterConfig3D:
    """Filter config with the accel and gyro white-noise stds multiplied by ``k``."""
    return dataclasses.replace(fc, accel_noise_std=fc.accel_noise_std * k, gyro_noise_std=fc.gyro_noise_std * k)


def _metrics(s, h) -> dict:
    ref = s.reference
    e = position_errors3(ref, h)
    es = error_state(ref, h)
    tilt, head = tilt_errors(ref, h), vertical_heading_errors(ref, h)
    nis = h.nis[h.updated]
    row = {
        "pos_rmse_m": float(np.sqrt(np.mean(e**2))),
        "pos_max_m": float(e.max()),
        "tilt_rmse_deg": float(np.degrees(np.sqrt(np.mean(tilt**2)))),
        "heading_rmse_deg": float(np.degrees(np.sqrt(np.mean(head**2)))),
        "mean_nees9": float(nees3(ref, h, slice(0, 9)).mean()),
        "mean_nees15": float(nees3(ref, h).mean()),
        "pos_containment_95": float(np.mean(nees3(ref, h, slice(0, 3)) <= CHI2_3DOF_95)),
        "mean_nis": float(nis.mean()),
        "nis_sum": float(nis.sum()), "nis_count": int(nis.size),
        "final_gyro_bias_err_deg_s": float(np.degrees(np.linalg.norm(es[-1, 12:15]))),
        "final_accel_bias_err": float(np.linalg.norm(es[-1, 9:12])),
    }
    for i, w in enumerate(s.outage_windows_s):
        k = np.flatnonzero(outage_mask(ref.t_ns, [w]))[-1]
        row[f"outage{i}_end_err_m"] = float(e[k])
        row[f"outage{i}_end_sd_m"] = float(np.sqrt(np.trace(h.P[k, 0:3, 0:3])))
    return row


def _seed_job(args: tuple) -> dict:
    cfg, fc, seed, scales, keep_series = args
    s = build_euroc_scenario(_sequence(str(cfg.path)), dataclasses.replace(cfg, seed=seed))
    out: dict = {"scales": {}}
    for k in scales:
        h = run_eskf(s.inputs, scaled(fc, k))
        out["scales"][k] = _metrics(s, h)
        if keep_series:
            tsd, hsd = attitude_sigmas(h)
            out.setdefault("series", {})[k] = {
                "pos_err": position_errors3(s.reference, h)[::DECIMATE],
                "pos_sd": np.sqrt(np.trace(h.P[:, 0:3, 0:3], axis1=1, axis2=2))[::DECIMATE],
                "tilt": tilt_errors(s.reference, h)[::DECIMATE], "tilt_sd": tsd[::DECIMATE],
                "head": np.abs(vertical_heading_errors(s.reference, h))[::DECIMATE], "head_sd": hsd[::DECIMATE],
                "nees9": nees3(s.reference, h, slice(0, 9))[::DECIMATE],
                "position": h.position[::DECIMATE], "bg": h.gyro_bias[::DECIMATE], "ba": h.accel_bias[::DECIMATE],
            }
    dr = run_strapdown(s.inputs)
    ed = position_errors3(s.reference, dr)
    t = s.reference.t_ns / 1e9
    out["strapdown"] = {f"err_at_{x}s_m": float(ed[np.searchsorted(t, x)]) for x in (10, 30, 60) if x < t[-1]}
    out["strapdown"]["final_err_m"] = float(ed[-1])
    if keep_series:
        out["dr_err"] = ed[::DECIMATE]
        out["dr_position"] = dr.position[::DECIMATE]
    return out


def run(cfg: EurocRunConfig, fc: FilterConfig3D, trials: int, scales: tuple[float, ...], workers: int) -> dict:
    jobs = [(cfg, fc, cfg.seed + i, scales, True) for i in range(trials)]
    with ProcessPoolExecutor(workers) as ex:
        per_seed = list(ex.map(_seed_job, jobs))
    by_scale = {}
    for k in scales:
        rows = [p["scales"][k] for p in per_seed]
        keys = [x for x in rows[0] if x not in ("nis_sum", "nis_count")]
        by_scale[k] = {x: _summary([r[x] for r in rows]) for x in keys}
        by_scale[k]["pooled_nis"] = sum(r["nis_sum"] for r in rows) / sum(r["nis_count"] for r in rows)
    chosen = min(scales, key=lambda k: abs(np.log(by_scale[k]["pooled_nis"] / 3.0)))
    strap = {x: _summary([p["strapdown"][x] for p in per_seed]) for x in per_seed[0]["strapdown"]}
    s0 = build_euroc_scenario(_sequence(str(cfg.path)), cfg)
    ref = s0.reference
    series = {
        "t": ref.t_ns[::DECIMATE] / 1e9,
        "ref_position": ref.position[::DECIMATE],
        "ref_bg": ref.gyro_bias[::DECIMATE], "ref_ba": ref.accel_bias[::DECIMATE],
        "fixes_t": s0.inputs.fixes.t_ns / 1e9, "fixes": s0.inputs.fixes.position,
        "dr_err": np.array([p["dr_err"] for p in per_seed]),
        "dr_position0": per_seed[0]["dr_position"],
        "by_scale": {k: {x: np.array([p["series"][k][x] for p in per_seed])
                         for x in per_seed[0]["series"][k]} for k in scales},
    }
    return {"by_scale": by_scale, "chosen_scale": chosen, "strapdown": strap, "series": series,
            "alignment": {"gyro_bias": s0.alignment.gyro_bias.tolist(),
                          "ref_gyro_bias_at_start": ref.gyro_bias[0].tolist(),
                          "accel_std": s0.alignment.accel_std.tolist(), "gyro_std": s0.alignment.gyro_std.tolist(),
                          "n_samples": s0.alignment.n_samples},
            "run_length_s": float(ref.t_ns[-1] / 1e9), "fixes_per_run": len(s0.inputs.fixes)}


def format_result(res: dict, name: str, trials: int) -> str:
    lines = [f"EuRoC {name}: real IMU, synthetic position fixes, {trials} seeds. "
             f"Run {res['run_length_s']:.1f} s, {res['fixes_per_run']} fixes. median [5th, 95th pct] across seeds",
             f"{'noise x':>8}{'pooled NIS':>11}{'NEES9':>8}{'NEES15':>8}{'in95':>7}{'pos RMSE':>10}{'max':>7}"
             f"{'tilt deg':>9}{'head deg':>9}{'bg err deg/s':>13}{'ba err':>8}"]
    for k, m in res["by_scale"].items():
        mark = "  <- NIS-tuned" if k == res["chosen_scale"] else ""
        lines.append(f"{k:>8g}{m['pooled_nis']:>11.2f}{m['mean_nees9']['median']:>8.1f}{m['mean_nees15']['median']:>8.1f}"
                     f"{m['pos_containment_95']['median']:>7.2f}{m['pos_rmse_m']['median']:>10.2f}"
                     f"{m['pos_max_m']['median']:>7.2f}{m['tilt_rmse_deg']['median']:>9.2f}"
                     f"{m['heading_rmse_deg']['median']:>9.2f}{m['final_gyro_bias_err_deg_s']['median']:>13.3f}"
                     f"{m['final_accel_bias_err']['median']:>8.3f}{mark}")
    m = res["by_scale"][res["chosen_scale"]]
    for key in sorted(x for x in m if x.startswith("outage")):
        v = m[key]
        lines.append(f"  NIS-tuned {key}: {v['median']:.2f} [{v['p05']:.2f}, {v['p95']:.2f}]")
    lines.append("  IMU-only strapdown (aligned start): " + ", ".join(
        f"{k.replace('_m', '').replace('_', ' ')} {v['median']:.1f} m" for k, v in res["strapdown"].items()))
    a = res["alignment"]
    lines.append(f"  static alignment ({a['n_samples']} samples): gyro bias {np.round(a['gyro_bias'], 5).tolist()} "
                 f"rad/s vs reference {np.round(a['ref_gyro_bias_at_start'], 5).tolist()}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ESKF on real EuRoC IMU data with synthetic position aiding.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--scales", type=float, nargs="+", default=list(DEFAULT_SCALES),
                    help="white-noise std multipliers to evaluate (default: 1 2 4 8 16)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--output", type=Path, default=None, help="default: results/<config name>")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    if args.trials < 1 or args.workers < 1 or any(k <= 0 for k in args.scales):
        ap.error("--trials and --workers must be >= 1 and scales > 0")
    cfg, fc = load_euroc_config(args.config)
    if not cfg.path.exists():
        print(f"EuRoC data not found at {cfg.path}; see data/README.md", file=sys.stderr)
        return 2
    out = args.output or (REPO_ROOT / "results" / args.config.stem)
    out.mkdir(parents=True, exist_ok=True)
    scales = tuple(sorted(set(args.scales)))
    res = run(cfg, fc, args.trials, scales, args.workers)
    print(format_result(res, args.config.stem, args.trials))

    prov = _provenance(args.config, cfg.seed)
    prov["data"] = (f"real IMU from EuRoC {cfg.path.name}; synthetic position fixes generated from the dataset "
                    "reference (not real GNSS); evaluation against the dataset reference trajectory")
    doc = {"trials": args.trials, "seeds": [cfg.seed, cfg.seed + args.trials - 1], "scales": list(scales),
           "chosen_scale": res["chosen_scale"], "by_scale": {str(k): v for k, v in res["by_scale"].items()},
           "strapdown": res["strapdown"], "alignment": res["alignment"], "run_length_s": res["run_length_s"],
           "filter": dataclasses.asdict(fc), "run": {k: (str(v) if isinstance(v, Path) else v)
                                                      for k, v in dataclasses.asdict(cfg).items()},
           "provenance": prov}
    (out / "summary.json").write_text(json.dumps(doc, indent=2))

    if not args.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.euroc_plots import plot_euroc_errors, plot_euroc_overview, plot_noise_tuning

        title = f"EuRoC {cfg.path.stem}: real IMU, synthetic position fixes"
        figs = [("euroc_tuning.png", plot_noise_tuning(res, title)),
                ("euroc_errors.png", plot_euroc_errors(res, [list(w) for w in cfg.outages_s], title)),
                ("euroc_overview.png", plot_euroc_overview(res, title))]
        for name, fig in figs:
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            print(f"wrote {out / name}")
    print(f"wrote {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
