"""Is the reference attitude offset from the IMU? A held-out check (evaluation only).

Usage::

    python -m aerotrace.experiments.euroc_reference_check \
        --configs configs/euroc_mh01.yaml configs/euroc_v101.yaml --trials 10 \
        [--camera-check results/camera_check/summary.json]

Motivation: on V1_01_easy the filter's tilt disagrees with the reference by
about 2.5 deg for the whole flight, while its accelerometer-bias estimate
matches the bias the reference reports on MH_01 (same IMU). If the reference
attitude carries a *constant* body-frame offset ``δ`` (for example a
mounting or marker-frame calibration error), then

    q_ref ≈ q_true ⊗ Exp(-δ)     =>     Log(q_ref* ⊗ q_est) ≈ δ + filter error.

Held-out test: estimate ``δ`` as the mean of ``Log(q_ref* ⊗ q_est)`` over the
first half of the run (after 20 s of settling), correct the reference by it,
and score only the second half. A real constant offset makes the corrected
NEES much smaller; with no offset, the "correction" only adds noise and
NEES gets no better (MH_01 serves as that control).

This never feeds the filter: it compares the filter's output with the
reference after the fact. The fitted offset also absorbs some of the
filter's own mean heading error in that half (heading and body-frame axes
mix at the IMU's steep mount), so the corrected attitude NEES is a rough
check, not a calibration. Position + velocity NEES (6 states) does not
depend on the reference attitude at all and is reported alongside.

With ``--camera-check``, the same second half is also scored against the
reference corrected by the offset that ``camera_check`` measured from the
images alone: an estimate that involves no filter output.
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

from aerotrace.datasets.euroc_scenario import build_euroc_scenario, load_euroc_config
from aerotrace.estimation.eskf3d import run_eskf
from aerotrace.evaluation.metrics3d import nees3, tilt_errors
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance
from aerotrace.experiments.run_euroc import DEFAULT_SCALES, _sequence, scaled
from aerotrace.geometry import quat_conjugate, quat_exp, quat_log, quat_multiply

SETTLE_S = 20.0


def _offset_check(config: str, scale: float, trial: int, settle_s: float = SETTLE_S,
                  camera_offset: list[float] | None = None) -> dict:
    cfg, fc = load_euroc_config(config)
    cfg = dataclasses.replace(cfg, seed=cfg.seed + trial)
    s = build_euroc_scenario(_sequence(str(cfg.path)), cfg)
    h = run_eskf(s.inputs, scaled(fc, scale))
    ref = s.reference
    t = ref.t_ns / 1e9
    split = settle_s + (t[-1] - settle_s) / 2
    fit, test = (t >= settle_s) & (t < split), t >= split
    if not fit.any() or not test.any():
        raise ValueError(f"{config}: run of {t[-1]:.1f} s is too short for a {settle_s:g} s settling period")
    d = quat_log(quat_multiply(quat_conjugate(ref.orientation), h.orientation))
    delta = d[fit].mean(axis=0)
    corrected = dataclasses.replace(
        ref, orientation=quat_multiply(ref.orientation, np.tile(quat_exp(delta), (t.size, 1))))
    out = {
        "offset_deg": np.degrees(delta).tolist(),
        "offset_norm_deg": float(np.degrees(np.linalg.norm(delta))),
        "nees9_raw": float(nees3(ref, h, slice(0, 9))[test].mean()),
        "nees9_corrected": float(nees3(corrected, h, slice(0, 9))[test].mean()),
        "nees6_pos_vel": float(nees3(ref, h, slice(0, 6))[test].mean()),
        "tilt_rmse_raw_deg": float(np.degrees(np.sqrt(np.mean(tilt_errors(ref, h)[test] ** 2)))),
        "tilt_rmse_corrected_deg": float(np.degrees(np.sqrt(np.mean(tilt_errors(corrected, h)[test] ** 2)))),
        "final_accel_bias": h.accel_bias[-1].tolist(),
        "reference_accel_bias": ref.accel_bias[-1].tolist(),
        "pooled_nis": float(h.nis[h.updated].mean()),
    }
    if camera_offset is not None:
        # An offset measured from the images alone (camera_check), not from this filter's output.
        cam = dataclasses.replace(ref, orientation=quat_multiply(
            ref.orientation, np.tile(quat_exp(np.radians(camera_offset)), (t.size, 1))))
        out["nees9_camera_corrected"] = float(nees3(cam, h, slice(0, 9))[test].mean())
        out["tilt_rmse_camera_corrected_deg"] = float(np.degrees(np.sqrt(np.mean(tilt_errors(cam, h)[test] ** 2))))
    return out


def _job(args: tuple) -> tuple[str, float, int, dict]:
    config, scale, trial, settle_s, cam = args
    return config, scale, trial, _offset_check(config, scale, trial, settle_s, cam)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--scales", type=float, nargs="+", default=list(DEFAULT_SCALES))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "euroc_reference_check")
    ap.add_argument("--settle-s", type=float, default=SETTLE_S, help="seconds skipped before the fit half")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--camera-check", type=Path, default=None,
                    help="camera_check summary.json: also score against the reference corrected by the "
                         "attitude offset measured from the images")
    a = ap.parse_args(argv)
    cam_offsets: dict[str, list[float]] = {}
    if a.camera_check is not None:
        seqs = json.loads(a.camera_check.read_text())["sequences"]
        cam_offsets = {name: r["body_offset_deg"] for name, r in seqs.items()}

    def cam_for(c: str) -> list[float] | None:
        if a.camera_check is None:
            return None
        seq = load_euroc_config(c)[0].path.stem
        if seq not in cam_offsets:
            raise ValueError(f"{a.camera_check} has no camera offset for {seq}")
        return cam_offsets[seq]

    jobs = [(c, k, i, a.settle_s, cam_for(c)) for c in a.configs for k in a.scales for i in range(a.trials)]
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            out = list(ex.map(_job, jobs))
    else:
        out = [_job(j) for j in jobs]

    summary: dict = {"trials": a.trials, "settle_s": a.settle_s, "configs": {}}
    keys = ["nees9_raw", "nees9_corrected", "nees6_pos_vel", "tilt_rmse_raw_deg", "tilt_rmse_corrected_deg",
            "offset_norm_deg", "pooled_nis"]
    if a.camera_check is not None:
        keys += ["nees9_camera_corrected", "tilt_rmse_camera_corrected_deg"]
    print(f"Reference-offset check, second half of each run only, {a.trials} seeds, median. "
          "Honest NEES: 9 (pos+vel+att), 6 (pos+vel).")
    for c in a.configs:
        name = Path(c).stem
        cfg, _ = load_euroc_config(c)
        summary["configs"][name] = {"provenance": _provenance(Path(c), cfg.seed), "by_scale": {},
                                    "camera_offset_deg": cam_for(c)}
        print(name)
        print("  noise x   NEES9 raw  NEES9 corr  NEES6 p+v  tilt raw  tilt corr  |offset| deg  pooled NIS")
        for k in a.scales:
            rows = [r for cc, kk, _, r in out if cc == c and kk == k]
            med = {key: float(np.median([r[key] for r in rows])) for key in keys}
            med["offset_deg"] = np.median([r["offset_deg"] for r in rows], axis=0).tolist()
            med["final_accel_bias"] = np.median([r["final_accel_bias"] for r in rows], axis=0).tolist()
            med["reference_accel_bias"] = rows[0]["reference_accel_bias"]
            summary["configs"][name]["by_scale"][f"{k:g}"] = med
            print(f"  {k:7g} {med['nees9_raw']:11.1f} {med['nees9_corrected']:11.1f} {med['nees6_pos_vel']:10.1f}"
                  f" {med['tilt_rmse_raw_deg']:9.2f} {med['tilt_rmse_corrected_deg']:10.2f}"
                  f" {med['offset_norm_deg']:13.2f} {med['pooled_nis']:11.2f}"
                  + (f"   camera-corrected: NEES9 {med['nees9_camera_corrected']:.1f}, "
                     f"tilt {med['tilt_rmse_camera_corrected_deg']:.2f}" if a.camera_check is not None else ""))
        for k, med in summary["configs"][name]["by_scale"].items():
            print(f"  x{k}: filter's final accel bias {np.round(med['final_accel_bias'], 3)} m/s^2, "
                  f"reference reports {np.round(med['reference_accel_bias'], 3)}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {a.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
