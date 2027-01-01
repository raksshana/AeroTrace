"""MSCKF (IMU + camera, no position fixes) vs. IMU-only strapdown on simulated flights.

Usage::

    python -m aerotrace.experiments.run_msckf_sim --config configs/msckf_sim.yaml --trials 50

Each seed draws a new IMU noise sequence, initial-estimate error, landmark
field, pixel noise and track losses (``simulation/camera3d.py``). The
filter sees the IMU, the feature tracks and the camera calibration; the
truth goes only to evaluation.

Reported per seed, summarized across seeds:

* position RMSE, final position error, and final error as a percentage of
  the distance flown (the usual drift figure for visual-inertial odometry);
* tilt and heading RMSE (heading about world-vertical);
* consistency: mean NEES of position, velocity, attitude (3 DOF each), the
  9 navigation states and all 15; the camera's pooled NIS per DOF (1 when
  the pixel noise model and the filter covariance are both right);
* gate acceptance, features used per frame, triangulation skips;
* IMU-only strapdown error at the end.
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

from aerotrace.config_vision import MsckfSimConfig, load_msckf_sim_config
from aerotrace.estimation.msckf import run_msckf
from aerotrace.estimation.strapdown import run_strapdown
from aerotrace.evaluation.metrics3d import nees3, position_errors3, tilt_errors, vertical_heading_errors
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance, _summary
from aerotrace.experiments.run_eskf3d import attitude_sigmas
from aerotrace.simulation.camera3d import simulate_camera
from aerotrace.simulation.scenario3d import build_scenario3d
from aerotrace.types3d import EstimatorInputs3D, PositionFixStream3D

DECIMATE = 20  # 10 Hz series
NEES_BLOCKS = {"pos": slice(0, 3), "vel": slice(3, 6), "att": slice(6, 9), "nav9": slice(0, 9), "all15": slice(0, 15)}


def no_fixes(inputs: EstimatorInputs3D) -> EstimatorInputs3D:
    """The same inputs with every position fix removed."""
    empty = PositionFixStream3D(np.zeros(0, dtype=np.int64), np.zeros((0, 3)))
    return EstimatorInputs3D(imu=inputs.imu, fixes=empty, initial=inputs.initial)


def seed_job(args: tuple[MsckfSimConfig, int]) -> dict:
    c, seed = args
    s = build_scenario3d(dataclasses.replace(c.scenario, seed=seed))
    inputs = no_fixes(s.inputs)
    feats, _ = simulate_camera(s.truth, c.camera, seed)
    h, st = run_msckf(inputs, feats, c.camera.calibration(), c.imu_filter, c.msckf,
                      calib_right=c.camera.calibration_right())
    truth = s.truth
    e = position_errors3(truth, h)
    dist = float(np.sum(np.linalg.norm(np.diff(truth.position, axis=0), axis=1)))
    tilt, head = tilt_errors(truth, h), vertical_heading_errors(truth, h)
    tsd, hsd = attitude_sigmas(h)
    nees = {k: nees3(truth, h, b) for k, b in NEES_BLOCKS.items()}
    dr = position_errors3(truth, run_strapdown(inputs))
    row = {
        "pos_rmse_m": float(np.sqrt(np.mean(e**2))),
        "final_err_m": float(e[-1]),
        "final_err_pct_distance": float(100.0 * e[-1] / dist),
        "distance_m": dist,
        "tilt_rmse_deg": float(np.degrees(np.sqrt(np.mean(tilt**2)))),
        "heading_rmse_deg": float(np.degrees(np.sqrt(np.mean(head**2)))),
        "mean_nees_heading": float(np.mean(head**2 / hsd**2)),
        **{f"mean_nees_{k}": float(v.mean()) for k, v in nees.items()},
        "nis_sum": float(st.feature_d2.sum()), "nis_dof": int(st.feature_dof.sum()),
        "nis_per_dof": st.pooled_nis_per_dof,
        "gate_accept_rate": float(st.feature_accepted.mean()),
        "features_per_frame": float(np.median(st.accepted_per_frame)),
        "tracked_per_frame": float(np.median([len(i) for i in feats.ids])),
        "triangulation_skips": st.triangulation_failures,
        "strapdown_final_err_m": float(dr[-1]),
    }
    d = slice(None, None, DECIMATE)
    series = {"pos_err": e[d], "pos_sd": np.sqrt(np.trace(h.P[:, 0:3, 0:3], axis1=1, axis2=2))[d],
              "tilt": tilt[d], "tilt_sd": tsd[d], "head": np.abs(head)[d], "head_sd": hsd[d],
              "dr_err": dr[d], **{f"nees_{k}": v[d] for k, v in nees.items()}}
    return {"row": row, "series": series, "t": truth.t_ns[d] / 1e9,
            "track": {"truth": truth.position[d], "est": h.position[d]}}


def run(c: MsckfSimConfig, trials: int, workers: int) -> dict:
    jobs = [(c, c.scenario.seed + i) for i in range(trials)]
    with ProcessPoolExecutor(workers) as ex:
        per = list(ex.map(seed_job, jobs))
    rows = [p["row"] for p in per]
    summary = {k: _summary([r[k] for r in rows]) for k in rows[0] if k not in ("nis_sum", "nis_dof")}
    summary["pooled_nis_per_dof"] = sum(r["nis_sum"] for r in rows) / sum(r["nis_dof"] for r in rows)
    series = {k: np.array([p["series"][k] for p in per]) for k in per[0]["series"]}
    return {"summary": summary, "series": series, "t": per[0]["t"], "track0": per[0]["track"], "trials": trials}


def format_result(res: dict) -> str:
    m = res["summary"]

    def f(k: str, p: int = 2) -> str:
        return f"{m[k]['median']:.{p}f} [{m[k]['p05']:.{p}f}, {m[k]['p95']:.{p}f}]"

    return "\n".join([
        f"MSCKF on simulated flights, {res['trials']} seeds, no position fixes. median [5th, 95th pct]",
        f"  distance flown       {m['distance_m']['median']:.0f} m",
        f"  position RMSE        {f('pos_rmse_m')} m",
        f"  final error          {f('final_err_m')} m  = {f('final_err_pct_distance', 3)} % of distance",
        f"  tilt / heading RMSE  {f('tilt_rmse_deg', 3)} / {f('heading_rmse_deg', 3)} deg",
        f"  mean NEES pos/vel/att (3 each)  {f('mean_nees_pos')} / {f('mean_nees_vel')} / {f('mean_nees_att')}",
        f"  mean NEES nav9 (9) / all15 (15) {f('mean_nees_nav9')} / {f('mean_nees_all15')}",
        f"  mean heading NEES (1)  {f('mean_nees_heading')}",
        f"  camera NIS per DOF (1)  pooled {m['pooled_nis_per_dof']:.3f}; gate accepts {f('gate_accept_rate', 3)}",
        f"  features used / tracked per frame  {f('features_per_frame', 0)} / {f('tracked_per_frame', 0)}",
        f"  IMU-only strapdown final error  {f('strapdown_final_err_m', 0)} m",
    ])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MSCKF (IMU + camera) on simulated flights.")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "msckf_sim.yaml")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "msckf_sim")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    if a.trials < 1 or a.workers < 1:
        ap.error("--trials and --workers must be >= 1")
    c = load_msckf_sim_config(a.config)
    res = run(c, a.trials, a.workers)
    print(format_result(res))
    a.output.mkdir(parents=True, exist_ok=True)
    prov = _provenance(a.config, c.scenario.seed)
    prov["data"] = "synthetic (simulated flight, IMU and camera landmarks; no position fixes)"
    doc = {"trials": a.trials, "seeds": [c.scenario.seed, c.scenario.seed + a.trials - 1],
           "summary": res["summary"], "scenario": str(c.scenario_path),
           "camera": dataclasses.asdict(c.camera), "msckf": dataclasses.asdict(c.msckf),
           "imu_filter": dataclasses.asdict(c.imu_filter), "provenance": prov}
    (a.output / "summary.json").write_text(json.dumps(doc, indent=2))
    if not a.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.msckf_plots import plot_msckf_sim

        fig = plot_msckf_sim(res)
        fig.savefig(a.output / "msckf_sim.png", dpi=150)
        plt.close(fig)
        print(f"wrote {a.output / 'msckf_sim.png'}")
    print(f"wrote {a.output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
