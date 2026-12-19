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
    """Error at the end of the outage and outage NEES, versus bias magnitude."""
    levels = result["levels"]
    b = np.array([lv["bias_magnitude_mps2"] for lv in levels])
    kf = [lv["estimators"]["Kalman filter"] for lv in levels]
    err = np.array([k["error_at_outage_end_m"]["mean"] for k in kf])
    err_sd = np.array([k["error_at_outage_end_m"]["std"] for k in kf])
    sigma = np.array([k["reported_sigma_at_outage_end_m"] for k in kf])
    nees_out = np.array([k["mean_nees_outage"]["mean"] for k in kf])
    theory = np.array([lv["theory_half_b_T2_m"] for lv in levels])
    predicted = np.array([k["predicted_error_at_outage_end_m"]["mean"] for k in kf])
    c = COLORS["Kalman filter"]

    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
        for ax in (ax1, ax2):
            _style(ax)

        ax1.errorbar(b, err, yerr=err_sd, color=c, marker="o", ms=6, lw=1.5, capsize=3,
                     label="Actual error (mean ± std over seeds)")
        ax1.plot(b, sigma, color=TRUTH, ls="--", lw=1.2, label="Reported 1σ")
        # Drawn on top with hollow markers: it coincides with the actual error.
        ax1.plot(b, predicted, color=TRUTH, lw=0, marker="s", ms=10, mfc="none", mew=1.2,
                 zorder=5, label="Predicted: start error + velocity error·T + ½·b·T²")
        ax1.plot(b, theory, color=TEXT_SECONDARY, lw=1.0, ls=":",
                 label="½·b·T² alone (bias during outage only)")
        ax1.set_xlabel("Accelerometer bias magnitude (m/s²)")
        ax1.set_ylabel("Position error at end of outage (m)")
        ax1.set_title("Error at the end of the 30 s outage")
        ax1.legend(loc="upper left")

        ax2.plot(b, nees_out, color=c, marker="o", ms=6, lw=1.5, label="Mean NEES during outage")
        ax2.axhline(4, color=TEXT_SECONDARY, lw=0.8, label="Honest value (4)")
        ax2.set_yscale("log")
        ax2.set_xlabel("Accelerometer bias magnitude (m/s²)")
        ax2.set_ylabel("Mean NEES during outage (log)")
        ax2.set_title("How overconfident the filter becomes")
        ax2.legend(loc="upper left")
        return fig
