"""Figure for the camera geometry check. Presentation only.

Left: median epipolar error against a deliberate shift of the reference
clock, one line per flight (the minimum should be at 0). Right: the
distribution of per-feature epipolar errors (log x) for stereo, temporal,
temporal after the fitted reference-attitude offset, and the
wrong-extrinsic control.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.visualization.plots import _RC, TEXT_SECONDARY, _style  # noqa: E402

SEQ_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6")
KIND = (("stereo", "stereo (calibration only)", "-"), ("temporal", "temporal (reference poses)", "-"),
        ("corrected", "temporal, reference offset removed", "--"), ("wrong", "control: extrinsic rotation ignored", ":"))


def plot_camera_check(summary: dict, series: dict) -> Figure:
    seqs = list(summary["sequences"])
    with plt.rc_context(_RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained")
        for ax in (a, b):
            _style(ax)
        for c, name in zip(SEQ_COLORS, seqs):
            r = summary["sequences"][name]
            a.plot(r["time_shift_scan_ms"], r["time_shift_median_px"], color=c, marker="o", ms=5, lw=1.8,
                   label=f"{name}: minimum at {r['best_time_shift_ms']:+.1f} ms")
        a.axvline(0.0, color=TEXT_SECONDARY, ls=":", lw=1)
        a.set_xlabel("Shift applied to the reference clock (ms)")
        a.set_ylabel("Median epipolar error (px)")
        a.set_ylim(bottom=0)
        a.set_title("Timing: camera vs. reference")
        a.legend(fontsize=8, loc="upper center")
        bins = np.logspace(-3, 2, 80)
        for c, name in zip(SEQ_COLORS, seqs):
            for key, label, ls in KIND:
                if key == "stereo" and name != seqs[0]:
                    continue
                e = np.clip(series[name][key], bins[0], bins[-1])
                h, _ = np.histogram(e, bins=bins)
                b.step(bins[:-1], h / h.sum(), where="post", color=c if key != "stereo" else "#3a3936",
                       ls=ls, lw=1.5, label=f"{name if key != 'stereo' else seqs[0]}: {label}")
        b.set_xscale("log")
        b.set_xlabel("Per-feature epipolar error (px, log)")
        b.set_ylabel("Fraction of features")
        b.set_title("Error distribution")
        b.legend(fontsize=7, loc="upper left")
        fig.suptitle("Camera geometry check on EuRoC: calibration, timing and reference poses",
                     fontsize=12, fontweight="bold")
    return fig
