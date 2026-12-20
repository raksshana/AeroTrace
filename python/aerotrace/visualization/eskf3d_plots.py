"""Figures for the 3D ESKF experiment. Presentation only.

ESKF = blue (the Kalman-filter colour used throughout), IMU-only strapdown =
orange (the dead-reckoning colour). Solid = actual error (median and 5-95 %
band across seeds); dashed = the filter's own predicted 1-sigma (median),
so the reader can see whether the filter's confidence matches reality.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.visualization.plots import _RC, TEXT_SECONDARY, TRUTH, _shade_outages, _style  # noqa: E402

ESKF, DR = "#2a78d6", "#eb6834"
AXIS_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


def _band(ax, t, data, color, label, scale=1.0):
    lo, med, hi = np.percentile(data * scale, [5, 50, 95], axis=0)
    ax.fill_between(t, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(t, med, color=color, lw=1.6, label=f"{label}: median, 5–95 % band")


def plot_eskf_summary(d: dict, name: str) -> Figure:
    t = d["t"]
    windows = [tuple(w) for w in d["outages_s"]]
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), layout="constrained")
        (a_pos, a_tilt), (a_head, a_nees) = axes
        for a in axes.flat:
            _style(a)
            _shade_outages(a, windows, t[-1])

        _band(a_pos, t, d["dr_err"], DR, "IMU-only strapdown")
        _band(a_pos, t, d["pos_err"], ESKF, "ESKF error")
        a_pos.plot(t, np.median(d["pos_sd"], axis=0), color=ESKF, ls="--", lw=1.2,
                   label="ESKF's own 1σ (median)")
        a_pos.set_yscale("log")
        a_pos.set_ylim(0.1, max(10.0, float(np.percentile(d["dr_err"], 95, axis=0).max()) * 3))
        a_pos.set_ylabel("3D position error (m, log)")
        a_pos.set_title("Position")
        a_pos.legend(fontsize=8, loc="upper left")

        for ax, key, sd, title in ((a_tilt, "tilt", "tilt_sd", "Tilt (roll/pitch) error"),
                                   (a_head, "head", "head_sd", "Heading (yaw) error, absolute")):
            _band(ax, t, d[key], ESKF, "ESKF error", scale=180 / np.pi)
            ax.plot(t, np.degrees(np.median(d[sd], axis=0)), color=ESKF, ls="--", lw=1.2,
                    label="ESKF's own 1σ (median)")
            ax.set_ylabel("Error (deg)")
            ax.set_title(title)
            ax.set_ylim(bottom=0)
            lo, hi = ax.get_ylim()
            ax.set_ylim(0, hi * 1.25)
            ax.legend(fontsize=8, loc="upper right")
        a_head.set_xlabel("Time (s)")

        mean_nees = np.mean(d["nees"], axis=0)
        a_nees.plot(t, mean_nees, color=ESKF, lw=1.3, label=f"Mean over {d['trials']} seeds")
        a_nees.axhline(15, color=TRUTH, lw=1.0, ls="--", label="Honest value (15)")
        a_nees.set_yscale("log")
        a_nees.set_ylim(1, max(100.0, float(mean_nees.max()) * 2))
        a_nees.set_ylabel("NEES, full 15-state (log)")
        a_nees.set_xlabel("Time (s)")
        a_nees.set_title("Honesty: NEES over time")
        a_nees.legend(fontsize=8, loc="upper right")
        fig.suptitle(f"3D error-state Kalman filter: {name}, {d['trials']} seeds (synthetic)",
                     x=0.01, ha="left", fontsize=13, fontweight="bold")
        return fig


def plot_bias_example(ex: dict) -> Figure:
    """One seed: bias estimates vs truth with the filter's ±2σ."""
    t = ex["t"]
    with plt.rc_context(_RC):
        fig, (a_a, a_g) = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
        for ax, est, tru, sd, scale, unit, title in (
                (a_a, ex["ba"], ex["ba_true"], ex["ba_sd"], 1.0, "m/s²", "Accelerometer bias"),
                (a_g, ex["bg"], ex["bg_true"], ex["bg_sd"], 180 / np.pi, "deg/s", "Gyroscope bias")):
            _style(ax)
            for i, axn in enumerate("xyz"):
                c = AXIS_COLORS[i]
                ax.fill_between(t, (est[:, i] - 2 * sd[:, i]) * scale, (est[:, i] + 2 * sd[:, i]) * scale,
                                color=c, alpha=0.15, lw=0)
                ax.plot(t, est[:, i] * scale, color=c, lw=1.4, label=f"{axn} estimate (±2σ band)")
                ax.plot(t, tru[:, i] * scale, color=c, lw=1.0, ls="--", label=f"{axn} truth")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel(f"Bias ({unit})")
            ax.set_title(title)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.35 * (hi - lo))
            ax.legend(fontsize=8, ncol=3, loc="upper right")
        fig.suptitle("Bias estimation, one seed (illustration, not a statistic)", x=0.01, ha="left",
                     fontsize=12, fontweight="bold")
        return fig
