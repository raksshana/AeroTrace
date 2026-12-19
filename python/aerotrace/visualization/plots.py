"""Matplotlib figures for a single scenario run.

Pure presentation: every function takes already-computed data and returns a
``Figure``. Nothing here computes metrics or touches an estimator.

Visual encoding (consistent across all figures):
    * ground truth      - neutral dark gray (it is the reference, not a series)
    * Kalman filter     - categorical slot 1 (blue)
    * dead reckoning    - categorical slot 2 (orange)
    * position fixes    - small gray dots; fixes removed by an outage - light 'x'
    * outage windows    - light gray background band, labelled
The blue/orange pair was checked with a color-vision-deficiency validator
(adjacent CVD dE 24.7, normal-vision dE 33.6; both well above thresholds).
Identity is never color-alone: every figure has a legend.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")  # headless, deterministic rendering for scripts and CI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.evaluation.metrics import position_errors, position_sigma  # noqa: E402
from aerotrace.types import EstimateHistory, Scenario  # noqa: E402

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"
TRUTH = "#3a3936"
FIX = "#8a8984"
OUTAGE_BAND = "#ecebe7"
COLORS = {"Kalman filter": "#2a78d6", "Dead reckoning": "#eb6834", "Bias-estimating KF": "#1baf7a"}
_FALLBACK = ["#2a78d6", "#eb6834", "#1baf7a"]

_RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "lines.linewidth": 1.5,
    "font.family": "sans-serif",
}


def _color(label: str, i: int) -> str:
    return COLORS.get(label, _FALLBACK[i % len(_FALLBACK)])


def _style(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)


def _shade_outages(ax: Axes, windows_s: Sequence[tuple[float, float]], t_max: float) -> None:
    for i, (s, e) in enumerate(windows_s):
        ax.axvspan(s, min(e, t_max), color=OUTAGE_BAND, lw=0, zorder=0,
                   label="Position-fix outage" if i == 0 else None)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_trajectories(scenario: Scenario, estimates: Sequence[EstimateHistory]) -> Figure:
    """Top-down map: truth, estimators, available and removed fixes.

    Two panels: the full extent (shows how far dead reckoning wanders) and a
    view zoomed to the true flight area (shows the filter's tracking quality).
    """
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
        truth = scenario.truth
        removed = ~scenario.fix_available
        for ax, title in zip(axes, ("Full extent", "Zoomed to the true flight area")):
            _style(ax)
            ax.plot(truth.position[:, 0], truth.position[:, 1], color=TRUTH, lw=1.2,
                    label="Ground truth", zorder=3)
            for i, est in enumerate(estimates):
                ax.plot(est.position[:, 0], est.position[:, 1], color=_color(est.label, i),
                        label=est.label, zorder=4)
            fx = scenario.inputs.fixes.position
            ax.scatter(fx[:, 0], fx[:, 1], s=10, color=FIX, lw=0, zorder=5,
                       label="Position fixes (used)")
            if removed.any():
                rx = scenario.all_fixes.position[removed]
                ax.scatter(rx[:, 0], rx[:, 1], s=18, marker="x", color=FIX, alpha=0.5,
                           lw=0.8, zorder=5, label="Fixes removed by outage (not used)")
            ax.plot(*truth.position[0], "o", ms=6, color=TRUTH, mec=SURFACE, mew=1.5, zorder=6)
            ax.annotate("start", truth.position[0], xytext=(8, -16), textcoords="offset points",
                        fontsize=8, color=TEXT_SECONDARY, zorder=7,
                        bbox={"boxstyle": "round,pad=0.2", "fc": SURFACE, "ec": "none"})
            ax.set_xlabel("East, x (m)")
            ax.set_ylabel("North, y (m)")
            ax.set_title(title)
            ax.set_aspect("equal", adjustable="datalim")
        # Zoom: truth bounding box plus a margin.
        lo, hi = truth.position.min(axis=0), truth.position.max(axis=0)
        pad = 0.12 * (hi - lo).max()
        axes[1].set_xlim(lo[0] - pad, hi[0] + pad)
        axes[1].set_ylim(lo[1] - pad, hi[1] + pad)
        axes[1].set_aspect("equal", adjustable="box")
        axes[0].legend(loc="best")
        fig.suptitle("2D trajectories (synthetic scenario)", x=0.01, ha="left",
                     fontsize=13, fontweight="bold", color=TEXT_PRIMARY)
        return fig


def plot_errors(scenario: Scenario, estimates: Sequence[EstimateHistory]) -> Figure:
    """Position error vs. time, with each estimator's own reported uncertainty.

    Top: Euclidean error (solid) and reported 1-sigma radius (dashed), log
    scale because dead-reckoning error spans orders of magnitude more than
    the filter's. Bottom two: Kalman-filter east/north error with its +-3-sigma
    envelope - a consistent filter keeps the error inside the band ~99.7% of
    the time per axis.
    """
    truth = scenario.truth
    windows = scenario.outage_windows_s
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [1.4, 1, 1]})
        t = truth.t
        for ax in axes:
            _style(ax)
            _shade_outages(ax, windows, t[-1])

        ax = axes[0]
        for i, est in enumerate(estimates):
            c = _color(est.label, i)
            ax.plot(est.t, position_errors(truth, est), color=c, label=f"{est.label}: actual error")
            ax.plot(est.t, position_sigma(est), color=c, lw=1.0, ls="--",
                    label=f"{est.label}: reported 1σ")
        ax.set_yscale("log")
        ax.set_ylabel("Position error (m, log scale)")
        ax.set_title("Position error and reported uncertainty")
        ax.legend(loc="upper left", ncol=3)

        kf = next((e for e in estimates if e.label == "Kalman filter"), None)
        if kf is not None:
            c = _color(kf.label, 0)
            for ax, axis, name in ((axes[1], 0, "East (x)"), (axes[2], 1, "North (y)")):
                err = kf.position[:, axis] - truth.position[:, axis]
                three_sigma = 3.0 * np.sqrt(kf.P[:, axis, axis])
                ax.fill_between(kf.t, -three_sigma, three_sigma, color=c, alpha=0.15, lw=0,
                                label="±3σ reported by filter")
                ax.plot(kf.t, err, color=c, lw=1.0, label="Actual error")
                ax.axhline(0, color=TEXT_SECONDARY, lw=0.6)
                ax.set_ylabel(f"{name} error (m)")
                ax.set_title(f"Kalman filter, {name.split()[0].lower()} error vs. its ±3σ envelope")
                ax.legend(loc="upper left", ncol=3)
        axes[-1].set_xlabel("Time (s)")
        return fig


def plot_innovations(est: EstimateHistory, windows_s: Sequence[tuple[float, float]]) -> Figure:
    """Kalman-filter innovations (z - H x_pred) at each applied fix, with +-3 sqrt(S).

    Innovations are computable without ground truth, so this is the
    diagnostic a real system could monitor online. Large spikes right after
    an outage are expected: the prediction has drifted, so the first fix
    'surprises' the filter - and S is correspondingly larger.
    """
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, layout="constrained")
        m = est.updated
        c = _color(est.label, 0)
        t_fix = est.t[m]
        # Break the band wherever fixes are missing (gap > 1.5x the typical
        # fix spacing) so no "expected spread" is drawn where none was computed.
        gap = np.r_[False, np.diff(t_fix) > 1.5 * np.median(np.diff(t_fix))] if t_fix.size > 1 \
            else np.zeros(t_fix.size, dtype=bool)
        for ax, axis, name in ((axes[0], 0, "East (x)"), (axes[1], 1, "North (y)")):
            _style(ax)
            _shade_outages(ax, windows_s, est.t[-1])
            bound = 3.0 * np.sqrt(est.S[m, axis, axis])
            seg_id = np.cumsum(gap)
            for i, seg in enumerate(np.unique(seg_id)):
                sel = seg_id == seg
                ax.fill_between(t_fix[sel], -bound[sel], bound[sel], color=c, alpha=0.15, lw=0,
                                step="mid", label="±3√S (expected spread)" if i == 0 else None)
            ax.plot(t_fix, est.innovation[m, axis], "o", ms=3.5, color=c, label="Innovation")
            ax.axhline(0, color=TEXT_SECONDARY, lw=0.6)
            ax.set_ylabel(f"{name} (m)")
            ax.set_title(f"{est.label} innovation, {name.split()[0].lower()}")
            ax.legend(loc="upper left", ncol=3)
        axes[-1].set_xlabel("Time (s)")
        return fig
