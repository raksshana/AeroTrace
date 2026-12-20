"""Figures for the gate-lockout study. Presentation only.

Colors by filter family (validated all-pairs for color-vision deficiency):
Plain KF blue, Gated KF magenta, Gated KF + recovery yellow, Huber KF green.
The three recovery variants share the yellow hue and differ by marker and
line style; every series is also labelled, since yellow and magenta are
below 3:1 contrast on the light surface.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from aerotrace.visualization.plots import _RC, TEXT_SECONDARY, _style  # noqa: E402

_BLUE, _MAGENTA, _YELLOW, _GREEN = "#2a78d6", "#e87ba4", "#eda100", "#008300"
_REC_STYLE = {3: (":", "v"), 5: ("-", "s"), 10: ("--", "^")}


def _look(name: str) -> dict:
    """Colour/marker/line style by filter family; works for the 2D and 3D names."""
    import re

    if name in ("Plain KF", "ESKF"):
        return {"color": _BLUE, "marker": "o", "ls": "-"}
    if name in ("Gated KF", "Gated ESKF"):
        return {"color": _MAGENTA, "marker": "D", "ls": "-"}
    if "Huber" in name:
        return {"color": _GREEN, "marker": "P", "ls": "-"}
    if "reset" in name:  # 3D comparison variant, de-emphasized
        return {"color": TEXT_SECONDARY, "marker": "x", "ls": "-."}
    m = re.search(r"N=(\d+)", name)
    ls, mk = _REC_STYLE.get(int(m.group(1)) if m else 5, ("-", "s"))
    return {"color": _YELLOW, "marker": mk, "ls": ls}


def _short(name: str) -> str:
    import re

    m = re.search(r"N=(\d+)(?:, (.+))?\)", name)
    if "recovery" in name and m:
        kind = {"suspend gate": " suspend", "reset pos/vel P": " reset pos/vel", "reset full P": " reset P"}
        return f"Recovery N={m.group(1)}{kind.get(m.group(2) or '', '')}"
    return name


def plot_stress(cases: list[dict], title: str | None = None) -> Figure:
    """Per burst case: % runs locked out, and RMSE median / 95th percentile."""
    names = list(cases[0]["estimators"])
    y = np.arange(len(names))[::-1]
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(len(cases), 2, figsize=(13, 2.2 + 2.6 * len(cases)),
                                 layout="constrained", squeeze=False)
        for row, case in zip(axes, cases):
            a1, a2 = row
            for a in row:
                _style(a)
                a.set_yticks(y, [_short(n) for n in names])
            for yi, name in zip(y, names):
                k, lk = case["estimators"][name], _look(name)
                lr = 100 * k["lockout_rate"]
                a1.barh(yi, lr, height=0.55, color=lk["color"])
                a1.text(lr + 1, yi, f"{lr:.1f} %", va="center", fontsize=8, color=TEXT_SECONDARY)
                med, p95 = k["rmse_m"]["median"], k["rmse_m"]["p95"]
                a2.plot([med, p95], [yi, yi], color=lk["color"], lw=2)
                a2.plot(med, yi, marker=lk["marker"], ms=8, color=lk["color"], ls="none")
                a2.plot(p95, yi, marker="|", ms=12, mew=2, color=lk["color"], ls="none")
                a2.text(p95 * 1.08, yi, f"{med:.1f} / {p95:.1f} m", va="center", fontsize=8,
                        color=TEXT_SECONDARY)
            case_title = (f"Burst of {case['count']} fixes, {case['magnitude_m']:g} m offset, "
                          f"from t = {case['start_s']:g} s")
            a1.set_title(f"{case_title}: runs locked out", loc="left", fontsize=10)
            a1.set_xlim(0, 110)
            a1.set_xlabel("Runs locked out (%)  (final error > 10 m)")
            a2.set_title("RMSE: median (marker) to 95th percentile (bar)", loc="left", fontsize=10)
            a2.set_xscale("log")
            lo = min(case["estimators"][n]["rmse_m"]["median"] for n in names)
            hi = max(case["estimators"][n]["rmse_m"]["p95"] for n in names)
            a2.set_xlim(lo * 0.8, hi * 4)
            a2.set_xlabel("RMSE over the run (m, log)")
        fig.suptitle(title or f"Lockout stress test, {cases[0]['trials']} seeds per case (synthetic)",
                     x=0.01, ha="left", fontsize=13, fontweight="bold")
        return fig


def plot_normal(results: list[dict], honest_nees: float = 4.0, title: str | None = None) -> Figure:
    """Normal conditions: did the fixes keep the gate's outlier protection?"""
    names = list(results[0]["levels"][0]["estimators"])
    cols = [("rmse_m", "median", "Typical accuracy: median RMSE (m)", False),
            ("rmse_m", "p95", "Bad runs: 95th-pct RMSE (m, log)", True),
            ("mean_nees", "mean", f"Honesty: mean NEES (log; honest = {honest_nees:g})", True),
            ("mean_weight_outliers", None, "Trust given to outliers (0–1)", False)]
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(len(results), 4, figsize=(17, 1.6 + 3.6 * len(results)),
                                 layout="constrained", squeeze=False)
        for row, res in zip(axes, results):
            p = np.array([lv["outlier_prob"] for lv in res["levels"]])
            std = res["levels"][0]["outlier_std_m"]
            for a, (key, stat, label, log) in zip(row, cols):
                _style(a)
                for name in names:
                    vals = np.array([lv["estimators"][name][key] if stat is None
                                     else lv["estimators"][name][key][stat] for lv in res["levels"]])
                    lk = _look(name)
                    sel = np.isfinite(vals)
                    a.plot(p[sel], vals[sel], color=lk["color"], marker=lk["marker"], ls=lk["ls"],
                           ms=6, lw=1.5, label=_short(name))
                if key == "mean_nees":
                    a.axhline(honest_nees, color=TEXT_SECONDARY, lw=0.8)
                if log:
                    a.set_yscale("log")
                if key == "mean_weight_outliers":
                    a.set_ylim(-0.03, 1.03)
                a.set_title(f"{label}\noutlier std {std:g} m", loc="left", fontsize=10)
                a.set_xlabel("Outlier probability per fix")
        axes[0, 0].legend(fontsize=8, loc="upper left")
        fig.suptitle(title or f"Normal conditions (independent outliers, 30 s outage), {results[0]['trials']} "
                     "seeds per level (synthetic)", x=0.01, ha="left", fontsize=13, fontweight="bold")
        return fig


def plot_lockout_example(ex: dict) -> Figure:
    """One seed where the plain gate locks out: every filter's error vs time."""
    t = ex["t_ns"] / 1e9
    bt = ex["burst_t_ns"] / 1e9
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(11, 5.2), layout="constrained")
        _style(ax)
        ax.axvspan(bt.min(), bt.max(), color=TEXT_SECONDARY, alpha=0.12, lw=0,
                   label="Outlier burst (truth, for illustration)")
        for name, e in ex["errors"].items():
            lk = _look(name)
            ax.plot(t, e, color=lk["color"], ls=lk["ls"], lw=1.4, label=_short(name))
            rt = ex["recovered_t_ns"][name] / 1e9
            if rt.size:
                idx = np.searchsorted(ex["t_ns"], ex["recovered_t_ns"][name])
                ax.plot(rt, np.maximum(e[idx], 0.05), ls="none", marker=lk["marker"], ms=8,
                        mfc="none", mec=lk["color"], mew=1.5)
        ax.plot([], [], ls="none", marker="s", mfc="none", mec=TEXT_SECONDARY, label="Recovery reset fired")
        ax.set_yscale("log")
        ax.set_ylim(top=max(float(e.max()) for e in ex["errors"].values()) * 20)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Position error (m, log)")
        ax.legend(loc="upper left", ncol=3, fontsize=8)
        fig.suptitle(f"Lockout example: seed {int(ex['seed'])} (first seed where the plain gate locks out; "
                     "illustration, not a statistic)", x=0.01, ha="left", fontsize=12, fontweight="bold")
        return fig
