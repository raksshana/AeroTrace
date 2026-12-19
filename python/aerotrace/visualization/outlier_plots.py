"""Figures for the outlier sweep. Presentation only.

Plain KF = blue (as everywhere), Gated KF = magenta; the pair was validated
for color-vision deficiency, and each filter also has its own marker shape.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.visualization.plots import (  # noqa: E402
    _RC,
    TEXT_SECONDARY,
    TRUTH,
    _shade_outages,
    _style,
)

COLORS = {"Plain KF": "#2a78d6", "Gated KF": "#e87ba4"}
MARKERS = {"Plain KF": "o", "Gated KF": "D"}


def plot_outlier_summary(result: dict) -> Figure:
    """RMSE, honesty (NEES) and outlier detection vs outlier probability."""
    levels = result["levels"]
    p = np.array([lv["outlier_prob"] for lv in levels])
    std = levels[0]["outlier_std_m"]

    with plt.rc_context(_RC):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
        for ax in (ax1, ax2, ax3):
            _style(ax)
        for name in ("Plain KF", "Gated KF"):
            est = [lv["estimators"][name] for lv in levels]
            c, m = COLORS[name], MARKERS[name]
            # Median and 5-95 % range: RMSE across seeds is heavy-tailed (rare
            # gate lockouts), so mean +- std would misrepresent the typical run.
            rmse = np.array([k["rmse_m"]["median"] for k in est])
            lo = rmse - np.array([k["rmse_m"]["p05"] for k in est])
            hi = np.array([k["rmse_m"]["p95"] for k in est]) - rmse
            ne = np.array([k["mean_nees"]["mean"] for k in est])
            ax1.errorbar(p, rmse, yerr=[lo, hi], color=c, marker=m, ms=7, lw=1.5, capsize=3,
                         label=f"{name}: median, 5–95 % range")
            ax2.plot(p, ne, color=c, marker=m, ms=7, lw=1.5, label=name)
            ax1.annotate(name, (p[-1], rmse[-1]), xytext=(-8, 8), textcoords="offset points",
                         ha="right", fontsize=8, color=TEXT_SECONDARY)
        gated = [lv["estimators"]["Gated KF"] for lv in levels]
        det = np.array([k["detection_rate"] for k in gated])
        fr = np.array([k["false_rejection_rate"] for k in gated])
        sel = ~np.isnan(det)
        ax3.plot(p[sel], 100 * det[sel], color=COLORS["Gated KF"], marker="D", ms=7, lw=1.5,
                 label="Outliers rejected (%)")
        ax3.plot(p, 100 * fr, color=COLORS["Gated KF"], marker="D", ms=7, lw=1.2, ls="--",
                 mfc="none", label="Good fixes wrongly rejected (%)")
        ax3.axhline(100 * (1 - result["gate_prob"]), color=TEXT_SECONDARY, lw=0.8,
                    label=f"Design false-rejection rate ({100 * (1 - result['gate_prob']):.1f} %)")
        for a, label in ((ax1, "RMSE over the run (m), across seeds"), (ax2, "Mean NEES (log)"), (ax3, "Percent")):
            a.set_xlabel("Outlier probability per fix")
            a.set_ylabel(label)
        ax1.set_title("Accuracy")
        ax2.axhline(4, color=TEXT_SECONDARY, lw=0.8, label="Honest value (4)")
        ax2.set_yscale("log")
        ax2.set_title("Honesty")
        ax3.set_title("Gated KF: detection")
        ax3.set_ylim(-3, 103)
        for a in (ax1, ax2, ax3):
            a.legend(loc="best", fontsize=8)
        fig.suptitle(f"Position-fix outliers (outlier std {std:g} m per axis), {result['trials']} seeds "
                     "per level (synthetic)", x=0.01, ha="left", fontsize=13, fontweight="bold")
        return fig


def plot_outlier_example(ex: dict) -> Figure:
    """One seed: position error of both filters, and the gate's NIS decisions."""
    t = ex["t_ns"] / 1e9
    fix_t = ex["fix_t_ns"] / 1e9
    is_out = ex["fix_is_outlier"]
    rows = np.searchsorted(ex["t_ns"], ex["fix_t_ns"])
    applied = ex["gated_applied"][rows]
    nis = ex["gated_nis"][rows]
    thr = float(ex["gate_threshold"])
    windows = [tuple(w) for w in ex["outages_s"]]

    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, layout="constrained")
        for ax in (ax1, ax2):
            _style(ax)
            _shade_outages(ax, windows, t[-1])
            for ft in fix_t[is_out]:
                ax.axvline(ft, color=TEXT_SECONDARY, lw=0.5, alpha=0.5, zorder=0)
        ax1.plot([], [], color=TEXT_SECONDARY, lw=0.5, label="Outlier fix (truth, for illustration)")
        ax1.plot(t, ex["plain_error"], color=COLORS["Plain KF"], lw=1.3, label="Plain KF")
        ax1.plot(t, ex["gated_error"], color=COLORS["Gated KF"], lw=1.3, label="Gated KF")
        ax1.set_ylabel("Position error (m)")
        ax1.set_title("Position error")
        ax1.legend(loc="upper left", ncol=2, fontsize=8)

        ax2.axhline(thr, color=TRUTH, lw=1.0, ls="--", label=f"Gate threshold (NIS = {thr:.1f})")
        c = COLORS["Gated KF"]
        ax2.scatter(fix_t[applied & ~is_out], nis[applied & ~is_out], s=14, color=c,
                    label="Good fix, applied")
        ax2.scatter(fix_t[~applied & is_out], nis[~applied & is_out], s=36, marker="x", color=c,
                    lw=1.3, label="Outlier, rejected")
        if np.any(applied & is_out):
            ax2.scatter(fix_t[applied & is_out], nis[applied & is_out], s=40, facecolors="none",
                        edgecolors=TRUTH, lw=1.2, label="Outlier, applied (missed)")
        if np.any(~applied & ~is_out):
            ax2.scatter(fix_t[~applied & ~is_out], nis[~applied & ~is_out], s=40, marker="s",
                        facecolors="none", edgecolors=c, lw=1.2, label="Good fix, rejected")
        ax2.set_yscale("log")
        finite = nis[np.isfinite(nis)]
        ax2.set_ylim(top=float(finite.max()) * 300)  # headroom for the legend
        ax2.set_ylabel("NIS (log)")
        ax2.set_xlabel("Time (s)")
        ax2.set_title("Gated KF decisions: NIS of each fix vs. the gate")
        ax2.legend(loc="upper left", ncol=3, fontsize=8)
        fig.suptitle(f"Outlier example: p = {float(ex['prob']):g}, outlier std {float(ex['outlier_std']):g} m, "
                     f"seed {int(ex['seed'])} (illustration, not a statistic)",
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        return fig
