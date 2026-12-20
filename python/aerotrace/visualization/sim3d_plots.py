"""Figures for the 3D simulator preview. Presentation only.

Per-axis series (x, y, z) use the first three categorical slots (blue,
orange, aqua), which validate all-pairs for color-vision deficiency; every
panel also has a legend.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.geometry import quat_to_euler  # noqa: E402
from aerotrace.visualization.plots import _RC, TEXT_SECONDARY, TRUTH, _style  # noqa: E402

AXIS_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


def plot_sim3d_overview(truth, imu, fixes, strapdown_position=None) -> Figure:
    """Flight path, attitude, and the simulated IMU readings (one seed)."""
    t = truth.t_ns / 1e9
    eul = quat_to_euler(truth.orientation)
    eul[:, 2] = np.unwrap(eul[:, 2])  # yaw is continuous; avoid drawing the ±180° wrap as a jump
    eul = np.degrees(eul)
    with plt.rc_context(_RC):
        fig = plt.figure(figsize=(15, 9), layout="constrained")
        gs = fig.add_gridspec(2, 3)
        ax_top, ax_alt, ax_att = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
        ax_gyro, ax_acc = fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[1, 2])
        for a in (ax_top, ax_alt, ax_att, ax_gyro, ax_acc):
            _style(a)

        ax_top.plot(truth.position[:, 0], truth.position[:, 1], color=TRUTH, lw=1.6, label="Truth")
        ax_top.scatter(fixes.position[:, 0], fixes.position[:, 1], s=8, color=TEXT_SECONDARY, label="Position fixes")
        if strapdown_position is not None:
            k = t <= 30.0
            ax_top.plot(strapdown_position[k, 0], strapdown_position[k, 1], color=AXIS_COLORS[1], lw=1.3,
                        label="IMU-only from true start, first 30 s")
        ax_top.set_aspect("equal", adjustable="datalim")
        ax_top.set_xlabel("x east (m)")
        ax_top.set_ylabel("y north (m)")
        ax_top.set_title("Flight path, top view")
        ax_top.legend(fontsize=8, loc="upper left")

        ax_alt.plot(t, truth.position[:, 2], color=TRUTH, lw=1.6, label="Truth")
        fix_t = fixes.t_ns / 1e9
        ax_alt.scatter(fix_t, fixes.position[:, 2], s=8, color=TEXT_SECONDARY, label="Position fixes")
        ax_alt.set_xlabel("Time (s)")
        ax_alt.set_ylabel("Altitude z (m)")
        ax_alt.set_title("Altitude")
        ax_alt.legend(fontsize=8, loc="upper right")

        for i, name in enumerate(("Roll", "Pitch (+ = nose down)", "Yaw")):
            ax_att.plot(t, eul[:, i], color=AXIS_COLORS[i], lw=1.4, label=name)
        ax_att.set_xlabel("Time (s)")
        ax_att.set_ylabel("Angle (deg)")
        ax_att.set_title("True orientation (yaw unwrapped)")
        ax_att.legend(fontsize=8, loc="upper left")

        for i, ax_name in enumerate("xyz"):
            ax_gyro.plot(t, np.degrees(imu.gyro[:, i]), color=AXIS_COLORS[i], lw=0.7,
                         label=f"Gyro {ax_name} (body)")
        ax_gyro.set_xlabel("Time (s)")
        ax_gyro.set_ylabel("Angular rate (deg/s)")
        ax_gyro.set_title("Simulated gyroscope (truth + noise)")
        lo, hi = ax_gyro.get_ylim()
        ax_gyro.set_ylim(lo, hi + 0.25 * (hi - lo))  # headroom for the legend
        ax_gyro.legend(fontsize=8, loc="upper right", ncol=3)

        for i, ax_name in enumerate("xyz"):
            ax_acc.plot(t, imu.accel[:, i], color=AXIS_COLORS[i], lw=0.7, label=f"Accel {ax_name} (body)")
        ax_acc.set_xlabel("Time (s)")
        ax_acc.set_ylabel("Specific force (m/s²)")
        ax_acc.set_title("Simulated accelerometer")
        ax_acc.annotate("z ≈ +9.81: reaction to gravity", (0.02, 0.74), xycoords="axes fraction", fontsize=8,
                        color=TEXT_SECONDARY)
        ax_acc.legend(fontsize=8, loc="center", bbox_to_anchor=(0.5, 0.6), ncol=3)

        fig.suptitle("3D simulator: one seed (synthetic; illustration)", x=0.01, ha="left",
                     fontsize=13, fontweight="bold")
        return fig


def plot_strapdown_drift(t_s: np.ndarray, cases: dict[str, np.ndarray], trials: int) -> Figure:
    """Position error of IMU-only navigation: median and 5-95 % band across seeds."""
    colors = {0: AXIS_COLORS[0], 1: AXIS_COLORS[1]}
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(11, 5.2), layout="constrained")
        _style(ax)
        for i, (name, err) in enumerate(cases.items()):
            lo, med, hi = np.percentile(err, [5, 50, 95], axis=0)
            c = colors[i % 2]
            ax.fill_between(t_s[1:], lo[1:], hi[1:], color=c, alpha=0.18, lw=0)
            ax.plot(t_s[1:], med[1:], color=c, lw=1.8, label=f"{name}: median, 5–95 % band")
            ax.annotate(f"{med[-1]:.0f} m", (t_s[-1], med[-1]), xytext=(-4, 6), textcoords="offset points",
                        ha="right", fontsize=8, color=TEXT_SECONDARY)
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-2)
        ax.set_xlabel("Time since start, no position fixes used (s)")
        ax.set_ylabel("Position error (m, log)")
        ax.set_title(f"IMU-only (strapdown) navigation drift, {trials} seeds (synthetic)", loc="left")
        ax.legend(fontsize=9, loc="lower right")
        return fig
