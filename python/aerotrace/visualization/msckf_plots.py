"""Figure for the simulated MSCKF experiment. Presentation only.

MSCKF = blue, IMU-only strapdown = orange (the colours used throughout).
Solid = actual error (median and 5-95 % band across seeds); dashed = the
filter's own predicted 1-sigma (median), so confidence can be compared
with reality. NEES is averaged over seeds; the grey band is where that
average falls 95 % of the time for an honest filter.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.estimation.msckf import chi2_quantile  # noqa: E402
from aerotrace.visualization.eskf3d_plots import _band  # noqa: E402
from aerotrace.visualization.plots import _RC, GRID, TEXT_SECONDARY, TRUTH, _style  # noqa: E402

MSCKF, DR = "#2a78d6", "#eb6834"
BLOCK_COLORS = {"pos": "#2a78d6", "vel": "#eb6834", "att": "#1baf7a"}
BLOCK_NAMES = {"pos": "position", "vel": "velocity", "att": "attitude"}


def plot_msckf_sim(res: dict) -> Figure:
    t, s, n = res["t"], res["series"], res["trials"]
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), layout="constrained")
        (a_pos, a_nees), (a_att, a_top) = axes
        for a in axes.flat:
            _style(a)

        _band(a_pos, t, s["dr_err"], DR, "IMU only")
        _band(a_pos, t, s["pos_err"], MSCKF, "MSCKF (IMU + camera)")
        a_pos.plot(t, np.median(s["pos_sd"], axis=0), color=MSCKF, ls="--", lw=1.2, label="MSCKF own 1σ (median)")
        a_pos.set_yscale("log")
        a_pos.set_ylim(1e-2, None)
        a_pos.set_xlabel("Time (s)")
        a_pos.set_ylabel("3D position error (m, log)")
        a_pos.set_title("Position error, no position fixes")
        a_pos.legend(fontsize=8, loc="upper left")

        lo, hi = chi2_quantile(3 * n, 0.025) / n, chi2_quantile(3 * n, 0.975) / n
        a_nees.axhspan(lo, hi, color=GRID, lw=0, label=f"honest 95 % band ({n} seeds)")
        a_nees.axhline(3.0, color=TEXT_SECONDARY, ls=":", lw=1)
        for k, c in BLOCK_COLORS.items():
            a_nees.plot(t, s[f"nees_{k}"].mean(axis=0), color=c, lw=1.3, label=BLOCK_NAMES[k])
        a_nees.set_xlabel("Time (s)")
        a_nees.set_ylabel("NEES, mean over seeds (3 DOF; ideal 3)")
        a_nees.set_ylim(0, max(8.0, float(np.nanmax([s[f'nees_{k}'].mean(axis=0) for k in BLOCK_COLORS])) * 1.05))
        a_nees.set_title("Honesty: does the filter's confidence match its errors?")
        a_nees.legend(fontsize=8, loc="upper left", ncols=2)

        for key, sd, c, name in (("tilt", "tilt_sd", "#1baf7a", "tilt"), ("head", "head_sd", "#8a5cd6", "heading")):
            _band(a_att, t, np.degrees(s[key]), c, name)
            a_att.plot(t, np.degrees(np.median(s[sd], axis=0)), color=c, ls="--", lw=1.2, label=f"{name}: own 1σ")
        a_att.set_xlabel("Time (s)")
        a_att.set_ylabel("Attitude error (deg)")
        a_att.set_ylim(bottom=0)
        a_att.set_title("Tilt is observable, heading is not (it slowly drifts)")
        a_att.legend(fontsize=8, loc="upper left", ncols=2)

        tr = res["track0"]
        a_top.plot(tr["truth"][:, 0], tr["truth"][:, 1], color=TRUTH, lw=2.2, label="truth")
        a_top.plot(tr["est"][:, 0], tr["est"][:, 1], color=MSCKF, lw=1.2, ls="--", label="MSCKF (first seed)")
        a_top.set_aspect("equal", adjustable="datalim")
        a_top.set_xlabel("East (m)")
        a_top.set_ylabel("North (m)")
        a_top.set_title("Top view")
        a_top.legend(fontsize=8, loc="upper left")
        fig.suptitle("MSCKF on simulated flights: IMU + camera landmarks, no position fixes",
                     fontsize=12, fontweight="bold")
    return fig


VARIANT_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6", "#c8a400", "#d63a8a")


def plot_msckf_euroc(res: dict) -> Figure:
    """One row per sequence: top view, position error and heading error, one colour per (camera mode, window).

    ``stereo_no_rest`` is left out: it lies on top of ``stereo`` (see the summary table).
    """
    names = list(res)
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(len(names), 3, figsize=(16, 4.6 * len(names)), layout="constrained", squeeze=False)
        for row, name in zip(axes, names):
            r = res[name]
            a_top, a_pos, a_head = row
            for a in row:
                _style(a)
            a_top.plot(r["ref_position"][:, 0], r["ref_position"][:, 1], color=TRUTH, lw=2.2, label="reference")
            shown = {k: v for k, v in r["variants"].items() if v["mode"] != "stereo_no_rest"}
            for c, (key, pv) in zip(VARIANT_COLORS, shown.items()):
                a_top.plot(pv["position0"][:, 0], pv["position0"][:, 1], color=c, lw=1.1, ls="--",
                           label=f"{key}, first seed")
                _band(a_pos, r["t"], pv["pos_err"], c, key)
                _band(a_head, r["t"], pv["head"], c, key)
            a_top.set_aspect("equal", adjustable="datalim")
            a_top.set_xlabel("x (m)")
            a_top.set_ylabel("y (m)")
            a_top.set_title(f"{name}: top view")
            a_top.legend(fontsize=7, loc="best")
            a_pos.set_xlabel("Time (s)")
            a_pos.set_ylabel("3D position error (m)")
            a_pos.set_ylim(bottom=0)
            a_pos.set_title(f"{name}: position error (no position fixes)")
            a_pos.legend(fontsize=7, loc="upper left")
            a_head.set_xlabel("Time (s)")
            a_head.set_ylabel("Heading error (deg)")
            a_head.set_ylim(bottom=0)
            a_head.set_title(f"{name}: heading error (cameras cannot observe it)")
            a_head.legend(fontsize=7, loc="upper left")
        fig.suptitle("MSCKF on EuRoC: real IMU + real cameras, no position fixes", fontsize=12, fontweight="bold")
    return fig
