"""Figures for the accelerometer-bias sweep. Presentation only.

Bias levels are ordered magnitudes, so they use an ordinal single-hue ramp
(light = small bias, dark = large bias), validated for monotone lightness and
visible step gaps. Reference lines (reported sigma, expected NEES, theory)
are neutral gray so they read as references, not as data series.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.visualization.plots import (  # noqa: E402
    _RC,
    COLORS,
    TEXT_SECONDARY,
    TRUTH,
    _shade_outages,
    _style,
)

# Ordinal blue ramp (validated): light -> dark for increasing bias.
_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]


def _ramp(n: int) -> list[str]:
    if n <= len(_RAMP):
        return _RAMP[-n:] if n > 1 else [_RAMP[-1]]
    raise ValueError(f"at most {len(_RAMP)} bias levels can be plotted")


def plot_bias_timeseries(result: dict, ensemble: dict) -> Figure:
    """Kalman-filter RMS error and mean NEES over time, one line per bias level."""
    t = ensemble["t_ns"] / 1e9
    levels = result["levels"]
    colors = _ramp(len(levels))
    trials = result["trials"]
    windows = [tuple(result["outage_s"])]

    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True, layout="constrained")
        for ax in (ax1, ax2):
            _style(ax)
            _shade_outages(ax, windows, t[-1])

        sigma = None
        for lv, c in zip(levels, colors):
            tag = f"b{lv['bias_magnitude_mps2']:g}_kalman_filter"
            ax1.plot(t, ensemble[f"{tag}_rms_error"], color=c, lw=1.5,
                     label=f"bias {lv['bias_magnitude_mps2']:g} m/s²")
            ax2.plot(t, ensemble[f"{tag}_mean_nees"], color=c, lw=1.5,
                     label=f"bias {lv['bias_magnitude_mps2']:g} m/s²")
            sigma = ensemble[f"{tag}_sigma"]
        ax1.plot(t, sigma, color=TRUTH, lw=1.2, ls="--",
                 label="Reported 1σ (identical at every bias level)")
        ax1.set_yscale("log")
        ax1.set_ylabel("RMS position error over seeds (m, log)")
        ax1.set_title("Kalman filter: actual error vs. the uncertainty it reports")
        ax1.legend(loc="upper left", ncol=3)

        half = 3.29 * np.sqrt(8 / trials)
        ax2.axhspan(4 - half, 4 + half, color=TEXT_SECONDARY, alpha=0.12, lw=0,
                    label=f"Honest range (4 ± {half:.2f}, {trials} seeds)")
        ax2.axhline(4, color=TEXT_SECONDARY, lw=0.8)
        ax2.set_yscale("log")
        ax2.set_ylabel("Mean NEES over seeds (log)")
        ax2.set_title("Kalman filter honesty (NEES): 4 = honest, above = overconfident")
        ax2.legend(loc="upper left", ncol=3)
        ax2.set_xlabel("Time (s)")
        fig.suptitle(f"Unmodeled accelerometer bias, {trials} seeds per level (synthetic)",
                     x=0.01, ha="left", fontsize=13, fontweight="bold")
        return fig


def plot_bias_summary(result: dict) -> Figure:
    """Error at the end of the outage and outage NEES vs. bias, for both filters.

    Each filter has its own color and marker shape (circle / triangle), so
    identity never relies on color alone.
    """
    levels = result["levels"]
    b = np.array([lv["bias_magnitude_mps2"] for lv in levels])
    theory = np.array([lv["theory_half_b_T2_m"] for lv in levels])
    markers = {"Kalman filter": "o", "Bias-estimating KF": "^"}

    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        for ax in (ax1, ax2):
            _style(ax)
        for label, _, title in _FILTERS:
            est = [lv["estimators"][label] for lv in levels]
            c, m = COLORS[label], markers[label]
            err = np.array([k["error_at_outage_end_m"]["mean"] for k in est])
            sd = np.array([k["error_at_outage_end_m"]["std"] for k in est])
            sigma = np.array([k["reported_sigma_at_outage_end_m"] for k in est])
            pred = np.array([k["predicted_error_at_outage_end_m"]["mean"] for k in est])
            nees_out = np.array([k["mean_nees_outage"]["mean"] for k in est])
            ax1.errorbar(b, err, yerr=sd, color=c, marker=m, ms=7, lw=1.5, capsize=3,
                         label=f"{title}: actual error (mean ± std)")
            ax1.plot(b, sigma, color=c, ls="--", lw=1.2, label=f"{title}: reported 1σ")
            ax1.plot(b, pred, color=TRUTH, lw=0, marker="s", ms=11, mfc="none", mew=1.0, zorder=5)
            ax1.annotate(title.split(" [")[0], (b[-1], err[-1]), xytext=(-8, 8),
                         textcoords="offset points", ha="right", fontsize=8, color=TEXT_SECONDARY)
            ax2.plot(b, nees_out, color=c, marker=m, ms=7, lw=1.5, label=title)
        ax1.plot([], [], color=TRUTH, lw=0, marker="s", ms=11, mfc="none", mew=1.0,
                 label="Predicted: start error + velocity error·T + ½·(b − b̂)·T²")
        ax1.plot(b, theory, color=TEXT_SECONDARY, lw=1.0, ls=":", label="½·b·T² alone")
        ax1.set_xlabel("Accelerometer bias magnitude (m/s²)")
        ax1.set_ylabel("Position error at end of outage (m)")
        ax1.set_title("Error at the end of the 30 s outage")
        ax1.legend(loc="upper left", fontsize=7.5)

        ax2.axhline(4, color=TEXT_SECONDARY, lw=0.8, label="Honest value (4)")
        ax2.set_yscale("log")
        ax2.set_xlabel("Accelerometer bias magnitude (m/s²)")
        ax2.set_ylabel("Mean NEES during outage (log)")
        ax2.set_title("Honesty during the outage")
        ax2.legend(loc="upper left")
        return fig


_FILTERS = (("Kalman filter", "kalman_filter", "Plain KF [p, v]"),
            ("Bias-estimating KF", "bias-estimating_kf", "Bias-estimating KF [p, v, b]"))


def plot_bias_comparison(result: dict, ensemble: dict) -> Figure:
    """Small multiples: plain vs. bias-estimating filter, error (top) and NEES (bottom).

    Each column is one filter; rows share a y-axis so the columns compare
    directly. Within a panel, lines are bias levels (light -> dark).
    """
    t = ensemble["t_ns"] / 1e9
    levels = result["levels"]
    colors = _ramp(len(levels))
    trials = result["trials"]
    windows = [tuple(result["outage_s"])]
    half = 3.29 * np.sqrt(8 / trials)

    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey="row",
                                 layout="constrained")
        for col, (_, key, title) in enumerate(_FILTERS):
            ax_e, ax_n = axes[0, col], axes[1, col]
            for ax in (ax_e, ax_n):
                _style(ax)
                _shade_outages(ax, windows, t[-1])
            sigma = None
            for lv, c in zip(levels, colors):
                tag = f"b{lv['bias_magnitude_mps2']:g}_{key}"
                lab = f"bias {lv['bias_magnitude_mps2']:g} m/s²"
                ax_e.plot(t, ensemble[f"{tag}_rms_error"], color=c, lw=1.4, label=lab)
                ax_n.plot(t, ensemble[f"{tag}_mean_nees"], color=c, lw=1.4, label=lab)
                sigma = ensemble[f"{tag}_sigma"]
            ax_e.plot(t, sigma, color=TRUTH, lw=1.2, ls="--", label="Reported 1σ")
            ax_n.axhspan(4 - half, 4 + half, color=TEXT_SECONDARY, alpha=0.12, lw=0,
                         label="Honest range")
            ax_n.axhline(4, color=TEXT_SECONDARY, lw=0.8)
            ax_e.set_title(f"{title}: RMS error vs. reported 1σ")
            ax_n.set_title(f"{title}: honesty (NEES, 4 = honest)")
            ax_e.set_yscale("log")
            ax_n.set_yscale("log")
            ax_n.set_xlabel("Time (s)")
        axes[0, 0].set_ylabel("RMS position error over seeds (m, log)")
        axes[1, 0].set_ylabel("Mean NEES over seeds (log)")
        axes[0, 0].legend(loc="upper left", ncol=2)
        axes[1, 0].legend(loc="upper left", ncol=2)
        fig.suptitle(f"Plain vs. bias-estimating Kalman filter under accelerometer bias, "
                     f"{trials} seeds per level (synthetic)", x=0.01, ha="left",
                     fontsize=13, fontweight="bold")
        return fig


def plot_bias_estimate(result: dict, ensemble: dict) -> Figure:
    """How the bias-estimating filter learns the bias while fixes are available.

    Top: mean estimated bias (component along the true bias direction) per
    level, with the true value as a dotted line of the same color. Bottom: the
    filter's own 1-sigma uncertainty in that component - identical at every
    level, since P does not depend on the data.
    """
    t = ensemble["t_ns"] / 1e9
    levels = result["levels"]
    colors = _ramp(len(levels))
    windows = [tuple(result["outage_s"])]
    key = "bias-estimating_kf"

    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained",
                                       gridspec_kw={"height_ratios": [1.6, 1]})
        for ax in (ax1, ax2):
            _style(ax)
            _shade_outages(ax, windows, t[-1])
        sig = None
        for lv, c in zip(levels, colors):
            b = lv["bias_magnitude_mps2"]
            tag = f"b{b:g}_{key}"
            ax1.plot(t, ensemble[f"{tag}_mean_bias_along"], color=c, lw=1.5,
                     label=f"Estimate (true bias {b:g})")
            ax1.axhline(b, color=c, lw=1.0, ls=":")
            sig = ensemble[f"{tag}_bias_sigma_along"]
        ax1.plot([], [], color=TEXT_SECONDARY, ls=":", lw=1.0, label="True bias (dotted, same color)")
        top = max(lv["bias_magnitude_mps2"] for lv in levels)
        ax1.set_ylim(-0.1 * top - 0.002, 1.45 * top + 0.002)  # headroom for the legend
        ax1.set_ylabel("Bias along true direction (m/s²)")
        ax1.set_title("Mean bias estimate over seeds (starts at 0: the bias is unknown)")
        ax1.legend(loc="upper left", ncol=3)
        ax2.plot(t, sig, color=COLORS["Bias-estimating KF"], lw=1.5,
                 label="Filter's reported 1σ of the bias")
        ax2.set_ylabel("Bias 1σ (m/s²)")
        ax2.set_xlabel("Time (s)")
        ax2.set_title("Bias uncertainty: shrinks with fixes, frozen during the outage")
        ax2.legend(loc="upper right")
        fig.suptitle(f"Bias-estimating Kalman filter: learning the bias, {result['trials']} seeds "
                     "(synthetic)", x=0.01, ha="left", fontsize=13, fontweight="bold")
        return fig
