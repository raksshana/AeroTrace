"""MSCKF on real EuRoC data: real IMU + real cameras, no position fixes (needs the ``vision`` extra).

Usage::

    python -m aerotrace.experiments.run_msckf_euroc --config configs/msckf_euroc.yaml --trials 10

For each sequence: the KLT tracker runs once on cam0 over the run window
(images only; with a stereo mode, each feature is also matched into cam1),
then the MSCKF runs per camera mode (``mono``, ``stereo``,
``stereo_no_rest``), window length and seed. The left tracks are the same
in every mode, so the modes differ only in the camera data used. Seeds
change only the synthetic start (heading-aid error, initial position
error); the IMU and images are the same real recording every time.

Metrics against the dataset reference (evaluation only): position RMSE,
final and maximum error, final error as a percentage of the distance
flown, tilt and heading RMSE, mean NEES of position, velocity and attitude
(3 DOF each) and of heading alone (1 DOF), the camera's pooled NIS per DOF, gate acceptance, frames
judged at rest, and the IMU-only strapdown error. No trajectory alignment
is applied: errors include the unobservable start (initial position and
heading error), as the filter would experience them.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from aerotrace import __version__
from aerotrace.config_vision import MsckfEurocConfig, load_msckf_euroc_config
from aerotrace.datasets.euroc import load_euroc, load_euroc_camera
from aerotrace.datasets.euroc_features import track_euroc
from aerotrace.datasets.euroc_scenario import build_euroc_scenario
from aerotrace.estimation.msckf import run_msckf
from aerotrace.estimation.strapdown import run_strapdown
from aerotrace.evaluation.metrics3d import nees3, position_errors3, tilt_errors, vertical_heading_errors
from aerotrace.experiments.run_2d import REPO_ROOT, _git_revision, _summary
from aerotrace.experiments.run_eskf3d import attitude_sigmas
from aerotrace.experiments.run_euroc import scaled
from aerotrace.experiments.run_msckf_sim import no_fixes
from aerotrace.types3d import CameraFeatureStream

DECIMATE = 20  # 10 Hz series


def _job(args: tuple) -> dict:
    run_cfg, fc, mc, scale, pos_std, seed, window, mode, feats, calib, calib_right = args
    seq = load_euroc(run_cfg.path)
    s = build_euroc_scenario(seq, dataclasses.replace(run_cfg, seed=seed, position_std=pos_std))
    inputs = no_fixes(s.inputs)
    mc = dataclasses.replace(mc, max_clones=window)
    if mode == "mono":
        feats, calib_right = dataclasses.replace(feats, xy_right=None), None
    elif mode == "stereo_no_rest":
        mc = dataclasses.replace(mc, zupt_max_disparity_px=0.0)
    h, st = run_msckf(inputs, feats, calib, scaled(fc, scale), mc, calib_right=calib_right)
    ref = s.reference
    e = position_errors3(ref, h)
    dist = float(np.sum(np.linalg.norm(np.diff(ref.position, axis=0), axis=1)))
    head = vertical_heading_errors(ref, h)
    _, head_sd = attitude_sigmas(h)
    row = {
        "pos_rmse_m": float(np.sqrt(np.mean(e**2))), "final_err_m": float(e[-1]), "max_err_m": float(e.max()),
        "final_err_pct_distance": float(100.0 * e[-1] / dist), "distance_m": dist,
        "tilt_rmse_deg": float(np.degrees(np.sqrt(np.mean(tilt_errors(ref, h) ** 2)))),
        "heading_rmse_deg": float(np.degrees(np.sqrt(np.mean(head**2)))),
        "final_heading_err_deg": float(np.degrees(abs(head[-1]))),
        "final_heading_sd_deg": float(np.degrees(head_sd[-1])),
        "mean_nees_heading": float(np.mean(head**2 / head_sd**2)),
        "mean_nees_pos": float(nees3(ref, h, slice(0, 3)).mean()),
        "mean_nees_vel": float(nees3(ref, h, slice(3, 6)).mean()),
        "mean_nees_att": float(nees3(ref, h, slice(6, 9)).mean()),
        "nis_per_dof": st.pooled_nis_per_dof, "gate_accept_rate": float(st.feature_accepted.mean()),
        "features_per_frame": float(np.median(st.accepted_per_frame)), "rest_frames": int(st.zupt.sum()),
        "strapdown_final_err_m": float(position_errors3(ref, run_strapdown(inputs))[-1]),
    }
    d = slice(None, None, DECIMATE)
    return {"row": row, "pos_err": e[d], "head": np.degrees(np.abs(head))[d], "t": ref.t_ns[d] / 1e9,
            "position": h.position[d], "ref_position": ref.position[d]}


def run(c: MsckfEurocConfig, trials: int, workers: int) -> dict:
    """Per sequence: results keyed by ``"<mode>, <window> poses"``."""
    out: dict = {}
    stereo = any(m != "mono" for m in c.modes)
    for path, run_cfg, fc in c.runs:
        seq = load_euroc(run_cfg.path)
        cam = load_euroc_camera(run_cfg.path, "cam0")
        cam_r = load_euroc_camera(run_cfg.path, "cam1") if stereo else None
        s0 = build_euroc_scenario(seq, run_cfg)
        t_end = s0.t0_ns + int(s0.inputs.imu.t_ns[-1])
        feats: CameraFeatureStream = track_euroc(cam, s0.t0_ns, t_end, cam_right=cam_r,
                                                 max_epipolar_px=c.max_epipolar_px)
        combos = [(m, w) for m in c.modes for w in c.windows]
        jobs = [(run_cfg, fc, c.msckf, c.imu_noise_scale, c.initial_position_std, run_cfg.seed + i, w, m, feats,
                 cam.calibration, cam_r.calibration if cam_r else None) for m, w in combos for i in range(trials)]
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_job, jobs))
        variants = {}
        for j, (m, w) in enumerate(combos):
            rs = res[j * trials:(j + 1) * trials]
            rows = [r["row"] for r in rs]
            variants[f"{m}, {w} poses"] = {"mode": m, "window": w,
                                           "summary": {k: _summary([r[k] for r in rows]) for k in rows[0]},
                                           "pos_err": np.array([r["pos_err"] for r in rs]),
                                           "head": np.array([r["head"] for r in rs]),
                                           "position0": rs[0]["position"]}
        matched = (float(np.mean([np.mean(~np.isnan(x[:, 0])) for x in feats.xy_right]))
                   if feats.xy_right is not None else None)
        out[seq.name] = {"config": str(path), "frames": len(feats), "run_length_s": float(s0.inputs.imu.t_ns[-1] / 1e9),
                         "stereo_matched_fraction": matched,
                         "t": res[0]["t"], "ref_position": res[0]["ref_position"], "variants": variants}
    return out


def format_result(res: dict, trials: int) -> str:
    lines = [f"MSCKF on EuRoC: real IMU + real camera, no position fixes, {trials} seeds. median [5th, 95th pct]"]
    for name, r in res.items():
        sm = r["stereo_matched_fraction"]
        lines.append(f"{name}: {r['run_length_s']:.0f} s, {r['frames']} frames"
                     + (f", {100 * sm:.0f} % of features matched in cam1" if sm is not None else ""))
        for w, pw in r["variants"].items():
            m = pw["summary"]

            def f(k: str, p: int = 2) -> str:
                return f"{m[k]['median']:.{p}f} [{m[k]['p05']:.{p}f}, {m[k]['p95']:.{p}f}]"

            lines += [
                f"  {w}: RMSE {f('pos_rmse_m')} m; final {f('final_err_m')} m "
                f"({f('final_err_pct_distance')} % of {m['distance_m']['median']:.0f} m); max {f('max_err_m')} m",
                f"    tilt {f('tilt_rmse_deg')} deg, heading {f('heading_rmse_deg')} deg (final {f('final_heading_err_deg')}, "
                f"own 1-sigma {f('final_heading_sd_deg')}); heading NEES (1) {f('mean_nees_heading', 1)}",
                f"    NEES pos/vel/att (3) {f('mean_nees_pos', 1)} / {f('mean_nees_vel', 1)} / {f('mean_nees_att', 1)}",
                f"    camera NIS/DOF {f('nis_per_dof')}, gate accepts {f('gate_accept_rate')}, "
                f"features used/frame {m['features_per_frame']['median']:.0f}, rest frames {m['rest_frames']['median']:.0f}",
                f"    IMU-only strapdown final error {m['strapdown_final_err_m']['median']:.0f} m",
            ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MSCKF on real EuRoC data (IMU + camera, no position fixes).")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "msckf_euroc.yaml")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "msckf_euroc")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    if a.trials < 1 or a.workers < 1:
        ap.error("--trials and --workers must be >= 1")
    c = load_msckf_euroc_config(a.config)
    missing = [str(r[1].path) for r in c.runs if not r[1].path.exists()]
    if missing:
        print(f"EuRoC data not found: {missing}; see data/README.md", file=sys.stderr)
        return 2
    res = run(c, a.trials, a.workers)
    print(format_result(res, a.trials))
    a.output.mkdir(parents=True, exist_ok=True)
    doc = {"trials": a.trials, "config": str(a.config), "imu_noise_scale": c.imu_noise_scale,
           "initial_position_std": c.initial_position_std, "msckf": dataclasses.asdict(c.msckf),
           "modes": list(c.modes), "max_epipolar_px": c.max_epipolar_px,
           "sequences": {n: {"config": r["config"], "frames": r["frames"], "run_length_s": r["run_length_s"],
                             "stereo_matched_fraction": r["stereo_matched_fraction"],
                             "variants": {k: pw["summary"] for k, pw in r["variants"].items()}}
                         for n, r in res.items()},
           "provenance": {"git": _git_revision(), "aerotrace": __version__, "python": platform.python_version(),
                          "numpy": np.__version__,
                          "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "data": "real EuRoC IMU and camera images; no position fixes; reference used for evaluation only"}}
    (a.output / "summary.json").write_text(json.dumps(doc, indent=2))
    if not a.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.msckf_plots import plot_msckf_euroc

        fig = plot_msckf_euroc(res)
        fig.savefig(a.output / "msckf_euroc.png", dpi=150)
        plt.close(fig)
        print(f"wrote {a.output / 'msckf_euroc.png'}")
    print(f"wrote {a.output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
