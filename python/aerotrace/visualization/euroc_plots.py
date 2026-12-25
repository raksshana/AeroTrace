"""Figures for the EuRoC experiment (real IMU, synthetic position fixes). Presentation only.

Same colour roles as the synthetic 3D figures: ESKF blue, IMU-only
strapdown orange, reference trajectory in the neutral "truth" ink. Solid =
actual error against the dataset reference (median and 5-95 % band across
seeds); dashed = the filter's own predicted 1-sigma (median). In the tuning
chart, NIS is aqua and NEES blue, both divided by their honest value so one
axis serves both (honest = 1).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.visualization.plots import _RC, TEXT_SECONDARY, TRUTH, _shade_outages, _style  # noqa: E402

ESKF, DR, NIS_C = "#2a78d6", "#eb6834", "#1baf7a"
AXIS_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


def _band(ax, t, data, color, label, scale=1.0):
    lo, med, hi = np.percentile(data * scale, [5, 50, 95], axis=0)
    ax.fill_between(t, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(t, med, color=color, lw=1.6, label=f"{label}: median, 5–95 % band")


def plot_noise_tuning(res: dict, title: str) -> Figure:
    scales = np.array(sorted(res["by_scale"]))
    m = [res["by_scale"][k] for k in scales]
    with plt.rc_context(_RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
        for ax in (a, b):
            _style(ax)
            ax.set_xscale("log", base=2)
            ax.set_xticks(scales, [f"×{k:g}" for k in scales])
            ax.axvline(res["chosen_scale"], color=TEXT_SECONDARY, ls=":", lw=1)
            ax.set_xlabel("IMU white-noise std given to the filter (× datasheet value)")
        nis = np.array([x["pooled_nis"] for x in m]) / 3.0
        nees = np.array([x["mean_nees9"]["median"] for x in m]) / 9.0
        a.axhline(1.0, color=TRUTH, lw=1, label="honest (= 1)")
        a.plot(scales, nis, color=NIS_C, marker="o", ms=8, lw=2, label="NIS / 3: filter-only, used for tuning")
        a.plot(scales, nees, color=ESKF, marker="s", ms=8, lw=2, label="NEES / 9: needs the reference, check only")
        a.set_yscale("log")
        a.set_ylabel("Ratio to honest value (log)")
        a.set_title("Honesty vs. assumed IMU noise (dotted: NIS-tuned choice)")
        a.legend(fontsize=8, loc="upper right")
        med = np.array([x["pos_rmse_m"]["median"] for x in m])
        lo = np.array([x["pos_rmse_m"]["p05"] for x in m])
        hi = np.array([x["pos_rmse_m"]["p95"] for x in m])
        b.fill_between(scales, lo, hi, color=ESKF, alpha=0.18, lw=0)
        b.plot(scales, med, color=ESKF, marker="s", ms=8, lw=2, label="ESKF: median, 5–95 % across seeds")
        b.set_ylim(bottom=0)
        b.set_ylabel("Position RMSE (m)")
        b.set_title("Accuracy vs. assumed IMU noise")
        b.legend(fontsize=8, loc="lower left")
        fig.suptitle(title, fontsize=12, fontweight="bold")
    return fig


def plot_euroc_errors(res: dict, outages: list, title: str) -> Figure:
    d = res["series"]
    t = d["t"]
    k = res["chosen_scale"]
    s = d["by_scale"][k]
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), layout="constrained")
        (a_pos, a_tilt), (a_head, a_nees) = axes
        for a in axes.flat:
            _style(a)
            _shade_outages(a, [tuple(w) for w in outages], t[-1])
            a.set_xlabel("Time since run start (s)")
        _band(a_pos, t, d["dr_err"], DR, "IMU-only strapdown")
        _band(a_pos, t, s["pos_err"], ESKF, "ESKF error")
        a_pos.plot(t, np.median(s["pos_sd"], axis=0), color=ESKF, ls="--", lw=1.2, label="ESKF's own 1σ (median)")
        a_pos.set_yscale("log")
        a_pos.set_ylim(0.05, 1e3)
        a_pos.set_ylabel("3D position error (m, log)")
        a_pos.set_title("Position vs. dataset reference")
        a_pos.legend(fontsize=8, loc="upper left")
        for ax, key, sd, ttl in ((a_tilt, "tilt", "tilt_sd", "Tilt (roll/pitch) error"),
                                 (a_head, "head", "head_sd", "Heading error (about world vertical), absolute")):
            _band(ax, t, s[key], ESKF, "ESKF error", scale=180 / np.pi)
            ax.plot(t, np.degrees(np.median(s[sd], axis=0)), color=ESKF, ls="--", lw=1.2,
                    label="ESKF's own 1σ (median)")
            ax.set_ylabel("Error (deg)")
            ax.set_title(ttl)
            ax.set_ylim(bottom=0)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
            ax.legend(fontsize=8, loc="upper right")
        a_nees.axhline(9.0, color=TRUTH, lw=1, label="honest (9)")
        a_nees.plot(t, s["nees9"].mean(axis=0), color=ESKF, lw=1.4, label="ESKF: mean over seeds")
        a_nees.set_yscale("log")
        a_nees.set_ylabel("NEES, position + velocity + attitude (log)")
        a_nees.set_title("Honesty over time")
        a_nees.legend(fontsize=8, loc="upper right")
        fig.suptitle(f"{title} — NIS-tuned filter (noise ×{k:g}), {d['dr_err'].shape[0]} seeds",
                     fontsize=12, fontweight="bold")
    return fig


def plot_euroc_overview(res: dict, title: str) -> Figure:
    d = res["series"]
    t = d["t"]
    s = d["by_scale"][res["chosen_scale"]]
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(14, 8.5), layout="constrained")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])
        a_xy = fig.add_subplot(gs[:, 0])
        a_bg, a_ba = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
        for a in (a_xy, a_bg, a_ba):
            _style(a)
        ref = d["ref_position"]
        a_xy.plot(ref[:, 0], ref[:, 1], color=TRUTH, lw=2.2, label="Dataset reference")
        a_xy.plot(s["position"][0][:, 0], s["position"][0][:, 1], color=ESKF, lw=1.2, label="ESKF (seed 0)")
        a_xy.scatter(d["fixes"][:, 0], d["fixes"][:, 1], s=10, color=TEXT_SECONDARY, alpha=0.6,
                     label="Synthetic position fixes (seed 0)", zorder=3)
        dr = d["dr_position0"]
        keep = t <= 15.0
        a_xy.plot(dr[keep, 0], dr[keep, 1], color=DR, lw=1.4, label="IMU-only strapdown, first 15 s")
        a_xy.set_aspect("equal", adjustable="box")
        pad = 2.0
        a_xy.set_xlim(ref[:, 0].min() - pad, ref[:, 0].max() + pad)
        a_xy.set_ylim(ref[:, 1].min() - pad, ref[:, 1].max() + pad)
        a_xy.set_xlabel("x (m, local frame)")
        a_xy.set_ylabel("y (m, local frame)")
        a_xy.set_title("Trajectory, top view")
        a_xy.legend(fontsize=8, loc="best")
        for ax, est, refb, unit, scale, ttl in (
                (a_bg, s["bg"][0], d["ref_bg"], "deg/s", 180 / np.pi, "Gyro bias: estimate vs. reference"),
                (a_ba, s["ba"][0], d["ref_ba"], "m/s²", 1.0, "Accelerometer bias: estimate vs. reference")):
            for i, (c, axname) in enumerate(zip(AXIS_COLORS, "xyz")):
                ax.plot(t, est[:, i] * scale, color=c, lw=1.4, label=f"{axname}: ESKF (seed 0)")
                ax.plot(t, refb[:, i] * scale, color=c, lw=1.0, ls="--", label=f"{axname}: reference")
            ax.set_ylabel(f"Bias ({unit})")
            ax.set_xlabel("Time since run start (s)")
            ax.set_title(ttl)
            ax.legend(fontsize=7, ncol=3, loc="best")
        fig.suptitle(title, fontsize=12, fontweight="bold")
    return fig
