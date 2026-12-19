"""Figures for the drifting-bias sweep. Presentation only.

Filters are identities -> categorical colors (blue / aqua / yellow, validated
as a set for color-vision deficiency), each with its own marker shape so
identity never depends on color alone. Drift levels are ordered magnitudes ->
the ordinal blue ramp, as in the bias sweep.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.experiments.drift_sweep import _KEYS, FILTERS  # noqa: E402
from aerotrace.visualization.bias_plots import _ramp  # noqa: E402
from aerotrace.visualization.plots import (  # noqa: E402
    _RC,
    TEXT_SECONDARY,
    TRUTH,
    _shade_outages,
    _style,
)

FILTER_COLORS = {
    "Plain KF": "#2a78d6",
    "Bias KF, constant model": "#1baf7a",
    "Bias KF, drift model": "#eda100",
}
FILTER_MARKERS = {"Plain KF": "o", "Bias KF, constant model": "^", "Bias KF, drift model": "s"}


def plot_drift_comparison(result: dict, ensemble: dict) -> Figure:
    """Small multiples: one column per filter; RMS error vs reported 1σ (top), NEES (bottom)."""
    t = ensemble["t_ns"] / 1e9
    levels = result["levels"]
    colors = _ramp(len(levels))
    trials = result["trials"]
    windows = [tuple(result["outage_s"])]
    half = 3.29 * np.sqrt(8 / trials)

    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True, sharey="row",
                                 layout="constrained")
        for col, name in enumerate(FILTERS):
            ax_e, ax_n = axes[0, col], axes[1, col]
            for ax in (ax_e, ax_n):
                _style(ax)
                _shade_outages(ax, windows, t[-1])
            for lv, c in zip(levels, colors):
                d = lv["drift_mps2_per_sqrt_s"]
                tag = f"d{d:g}_{_KEYS[name]}"
                lab = f"drift {d:g} m/s²/√s"
                ax_e.plot(t, ensemble[f"{tag}_rms_error"], color=c, lw=1.3, label=lab)
                ax_e.plot(t, ensemble[f"{tag}_sigma"], color=c, lw=0.9, ls="--")
                ax_n.plot(t, ensemble[f"{tag}_mean_nees"], color=c, lw=1.3, label=lab)
            ax_e.plot([], [], color=TRUTH, lw=0.9, ls="--", label="Reported 1σ (dashed, same color)")
            ax_n.axhspan(4 - half, 4 + half, color=TEXT_SECONDARY, alpha=0.12, lw=0, label="Honest range")
            ax_n.axhline(4, color=TEXT_SECONDARY, lw=0.8)
            ax_e.set_yscale("log")
            ax_n.set_yscale("log")
            ax_e.set_title(f"{name}: RMS error vs. reported 1σ")
            ax_n.set_title(f"{name}: NEES (4 = honest)")
            ax_n.set_xlabel("Time (s)")
        axes[0, 0].set_ylabel("RMS position error over seeds (m, log)")
        axes[1, 0].set_ylabel("Mean NEES over seeds (log)")
        axes[0, 0].legend(loc="upper left", fontsize=7.5)
        axes[1, 0].legend(loc="upper left", fontsize=7.5)
        fig.suptitle(f"Drifting accelerometer bias, {trials} seeds per level (synthetic)",
                     x=0.01, ha="left", fontsize=13, fontweight="bold")
        return fig


def plot_drift_summary(result: dict) -> Figure:
    """Error at the end of the outage and outage NEES vs drift rate, for each filter."""
    levels = result["levels"]
    d = np.array([lv["drift_mps2_per_sqrt_s"] for lv in levels])

    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        for ax in (ax1, ax2):
            _style(ax)
        for name in FILTERS:
            est = [lv["estimators"][name] for lv in levels]
            c, m = FILTER_COLORS[name], FILTER_MARKERS[name]
            err = np.array([k["error_at_outage_end_m"]["mean"] for k in est])
            sd = np.array([k["error_at_outage_end_m"]["std"] for k in est])
            sig = np.array([k["reported_sigma_at_outage_end_m"] for k in est])
            ne = np.array([k["mean_nees_outage"]["mean"] for k in est])
            ax1.errorbar(d, err, yerr=sd, color=c, marker=m, ms=7, lw=1.5, capsize=3,
                         label=f"{name}: actual error (mean ± std)")
            ax1.plot(d, sig, color=c, ls="--", lw=1.1, label=f"{name}: reported 1σ")
            ax2.plot(d, ne, color=c, marker=m, ms=7, lw=1.5, label=name)
            ax2.annotate(name, (d[-1], ne[-1]), xytext=(-6, 6), textcoords="offset points",
                         ha="right", fontsize=8, color=TEXT_SECONDARY)
        ax1.set_xlabel("Bias drift rate σ_rw (m/s²/√s)")
        ax1.set_ylabel("Position error at end of outage (m)")
        ax1.set_title("Error at the end of the 30 s outage")
        ax1.legend(loc="upper left", fontsize=7.5)
        ax2.axhline(4, color=TEXT_SECONDARY, lw=0.8, label="Honest value (4)")
        ax2.set_yscale("log")
        ax2.set_xlabel("Bias drift rate σ_rw (m/s²/√s)")
        ax2.set_ylabel("Mean NEES during outage (log)")
        ax2.set_title("Honesty during the outage")
        ax2.legend(loc="upper left", fontsize=8)
        return fig


def plot_drift_tracking(example: dict) -> Figure:
    """One seed: true (drifting) bias vs both bias filters' estimates with ±2σ bands."""
    t = example["t_ns"] / 1e9
    drift = float(example["drift"])
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
        for axis, ax, comp in ((0, axes[0], "East (x)"), (1, axes[1], "North (y)")):
            _style(ax)
            ax.plot(t, example["true_bias"][:, axis], color=TRUTH, lw=1.4, label="True bias", zorder=4)
            for name in ("Bias KF, constant model", "Bias KF, drift model"):
                key = _KEYS[name]
                c = FILTER_COLORS[name]
                b, sd = example[f"{key}_bias"][:, axis], example[f"{key}_bias_std"][:, axis]
                ax.fill_between(t, b - 2 * sd, b + 2 * sd, color=c, alpha=0.18, lw=0)
                ax.plot(t, b, color=c, lw=1.3, label=f"{name}: estimate ± 2σ")
            ax.set_ylabel(f"{comp} bias (m/s²)")
            ax.set_title(f"{comp} bias")
            ax.legend(loc="upper left", fontsize=8)
        axes[-1].set_xlabel("Time (s)")
        fig.suptitle(f"Tracking a drifting bias (σ_rw = {drift:g} m/s²/√s, single seed "
                     f"{int(example['seed'])}; illustration, not a statistic)",
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        return fig
