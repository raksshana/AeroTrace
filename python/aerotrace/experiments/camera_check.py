"""Camera calibration, timing and reference-pose check on EuRoC (needs the ``vision`` extra).

Usage::

    python -m aerotrace.experiments.camera_check \
        --data data/raw/euroc/MH_01_easy.zip data/raw/euroc/V1_01_easy.zip

Before camera measurements go into a filter, this checks with epipolar
geometry (see ``evaluation/camera_geometry.py``) that the pieces fit:

1. **Stereo:** left/right matches against the calibrated extrinsics alone.
2. **Temporal:** tracks over ``--gap`` frames against camera poses from the
   reference trajectory and the camera-to-body extrinsics.
3. **Timing:** the temporal check with the reference shifted in time; the
   minimum should sit at zero shift.
4. **Controls:** deliberately wrong extrinsics must give much larger errors,
   or the check would not be able to detect anything.
5. **Reference attitude:** the constant body-frame attitude offset that best
   explains the camera motion, per flight.

Tracking (``vision/tracking.py``) sees only images. Reference poses are used
here for checking, never by an estimator.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from aerotrace import __version__
from aerotrace.datasets.euroc import load_euroc, load_euroc_camera
from aerotrace.evaluation.camera_geometry import (
    build_pairs,
    camera_poses,
    fit_body_offset,
    pair_errors_px,
    robust_cost,
    stereo_errors_px,
)
from aerotrace.experiments.run_2d import REPO_ROOT, _git_revision
from aerotrace.vision.tracking import KltTracker, TrackerParams, decode_png, match_stereo

SHIFTS_MS = tuple(range(-20, 21, 2))


def _stats(e: np.ndarray) -> dict:
    return {"median_px": float(np.median(e)), "p90_px": float(np.percentile(e, 90)),
            "frac_below_1px": float(np.mean(e < 1.0)), "n": int(e.size)}


def _vertex_ms(shifts: np.ndarray, med: np.ndarray) -> float:
    """Sub-step minimum of the shift scan: parabola through the lowest point and its neighbours."""
    i = int(np.clip(np.argmin(med), 1, len(med) - 2))
    a, b, _ = np.polyfit(shifts[i - 1:i + 2], med[i - 1:i + 2], 2)
    return float(-b / (2 * a))


def check_sequence(path: Path, gap: int, stride: int, stereo_every: int, max_frames: int | None,
                   params: TrackerParams) -> tuple[dict, dict]:
    seq = load_euroc(path)
    cam0, cam1 = load_euroc_camera(path, "cam0"), load_euroc_camera(path, "cam1")
    k0, k1 = cam0.calibration, cam1.calibration
    ref = seq.reference
    inside = np.where((cam0.t_ns >= ref.t_ns[0] + 25_000_000) & (cam0.t_ns <= ref.t_ns[-1] - 25_000_000))[0]
    frames = inside if max_frames is None else inside[:max_frames]
    t_ns = cam0.t_ns[frames]
    if not np.array_equal(cam0.t_ns, cam1.t_ns):
        raise ValueError(f"{path}: cam0 and cam1 timestamps differ")

    tracker = KltTracker(params)
    ids, rays, stereo = [], [], []
    for n, i in enumerate(frames):
        img = decode_png(cam0.read_png(int(i)))
        ff = tracker.track(img)
        ids.append(ff.ids)
        rays.append(k0.intrinsics.bearing(ff.uv))
        if n % stereo_every == 0 and ff.uv.shape[0]:
            uv_r, ok = match_stereo(img, decode_png(cam1.read_png(int(i))), ff.uv, params)
            stereo.append(stereo_errors_px(k0, k1, rays[-1][ok], k1.intrinsics.bearing(uv_r[ok])))
    stereo_e = np.concatenate(stereo)
    pairs = build_pairs(ids, rays, gap, stride)
    f = k0.intrinsics.fx

    def temporal(shift_ms: float = 0.0, calib=k0, offset=None) -> np.ndarray:
        R, p = camera_poses(ref, calib, t_ns, int(round(shift_ms * 1e6)), offset)
        return pair_errors_px(pairs, R, p, f)

    base = temporal()
    scan = np.array([np.median(temporal(s)) for s in SHIFTS_MS])
    wrong_rot = temporal(calib=type(k0)(k0.name, k0.intrinsics, np.eye(3), k0.p_BC, k0.rate_hz))
    inverted = temporal(calib=type(k0)(k0.name, k0.intrinsics, k0.R_BC.T, -k0.R_BC.T @ k0.p_BC, k0.rate_hz))
    offset, _ = fit_body_offset(pairs, ref, k0, t_ns)
    corrected = temporal(offset=offset)
    res = {
        "sequence": seq.name,
        "frames": int(frames.size),
        "features_per_frame_median": float(np.median([len(x) for x in ids])),
        "track_pairs": int(pairs.frame_a.size),
        "stereo": _stats(stereo_e),
        "temporal": _stats(base),
        "temporal_robust_cost_px": robust_cost(base),
        "time_shift_scan_ms": list(SHIFTS_MS),
        "time_shift_median_px": scan.tolist(),
        "best_time_shift_ms": _vertex_ms(np.array(SHIFTS_MS, dtype=float), scan),
        "control_extrinsic_rotation_identity": _stats(wrong_rot),
        "control_extrinsic_inverted": _stats(inverted),
        "body_offset_deg": np.degrees(offset).tolist(),
        "body_offset_norm_deg": float(np.degrees(np.linalg.norm(offset))),
        "temporal_offset_corrected": _stats(corrected),
        "temporal_offset_corrected_robust_cost_px": robust_cost(corrected),
    }
    series = {"stereo": stereo_e, "temporal": base, "corrected": corrected, "wrong": wrong_rot}
    return res, series


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="EuRoC sequence .zip files or folders")
    ap.add_argument("--gap", type=int, default=5, help="frames between the two views (5 = 0.25 s)")
    ap.add_argument("--stride", type=int, default=2, help="use every n-th frame as a pair start")
    ap.add_argument("--stereo-every", type=int, default=20)
    ap.add_argument("--max-frames", type=int, default=None, help="limit frames per sequence (tests)")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "camera_check")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    params = TrackerParams()
    summary: dict = {
        "provenance": {"git": _git_revision(), "aerotrace": __version__, "python": platform.python_version(),
                       "numpy": np.__version__, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "data": "real EuRoC images; reference poses used for checking only"},
        "tracker": asdict(params), "gap_frames": a.gap, "stride": a.stride, "sequences": {},
    }
    all_series = {}
    for path in a.data:
        res, series = check_sequence(path, a.gap, a.stride, a.stereo_every, a.max_frames, params)
        summary["sequences"][res["sequence"]] = res
        all_series[res["sequence"]] = series
        s, t = res["stereo"], res["temporal"]
        print(f"{res['sequence']}: {res['frames']} frames, {res['features_per_frame_median']:.0f} features/frame, "
              f"{res['track_pairs']} frame pairs (gap {a.gap})")
        print(f"  stereo    (calibration only)      median {s['median_px']:.3f} px, p90 {s['p90_px']:.3f}, "
              f"<1 px {s['frac_below_1px']:.1%}, n {s['n']}")
        print(f"  temporal  (reference + extrinsics) median {t['median_px']:.3f} px, p90 {t['p90_px']:.3f}, "
              f"<1 px {t['frac_below_1px']:.1%}, n {t['n']}")
        print("  time shift scan (ms: median px): "
              + ", ".join(f"{m:+d}: {v:.3f}" for m, v in zip(res["time_shift_scan_ms"], res["time_shift_median_px"])
                          if m % 10 == 0 or abs(m) <= 4)
              + f"; minimum at {res['best_time_shift_ms']:+.2f} ms")
        print(f"  control: extrinsic rotation = identity  median {res['control_extrinsic_rotation_identity']['median_px']:.2f} px;"
              f"  extrinsic inverted  median {res['control_extrinsic_inverted']['median_px']:.2f} px")
        print(f"  best constant body-attitude offset of the reference: {np.round(res['body_offset_deg'], 2)} deg "
              f"(|δ| = {res['body_offset_norm_deg']:.2f} deg); temporal median "
              f"{t['median_px']:.3f} -> {res['temporal_offset_corrected']['median_px']:.3f} px")
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {a.output / 'summary.json'}")
    if not a.no_plots:
        from aerotrace.visualization.camera_plots import plot_camera_check

        fig = plot_camera_check(summary, all_series)
        fig.savefig(a.output / "camera_check.png", dpi=150)
        print(f"wrote {a.output / 'camera_check.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
