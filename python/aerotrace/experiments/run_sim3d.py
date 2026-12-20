"""Preview the 3D simulator and measure IMU-only (strapdown) drift.

No filter yet: this shows what the simulated sensors look like and how fast
dead reckoning drifts in 3D, which is the problem the 3D filter will solve.

Two drift cases over many seeds (same seeds for both):

* **Sensor noise only**: strapdown starts from the *true* initial state
  (an idealization used only to isolate the effect of IMU noise).
* **Noise + realistic start**: strapdown starts from the simulated initial
  estimate (errors 2 m, 0.5 m/s, ~2° per axis by default), as a real
  system would.

Usage::

    python -m aerotrace.experiments.run_sim3d --config configs/sim3d_default.yaml --trials 30
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from aerotrace.config3d import load_config3d
from aerotrace.estimation.strapdown import run_strapdown
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance, _summary
from aerotrace.simulation.scenario3d import build_scenario3d
from aerotrace.types3d import EstimatorInputs3D, InitialEstimate3D

CASES = ("Sensor noise only (true start)", "Noise + realistic start")
REPORT_TIMES_S = (10.0, 30.0, 60.0, 120.0)


def _true_start(s) -> EstimatorInputs3D:
    tr = s.truth
    ini = InitialEstimate3D(tr.position[0].copy(), tr.velocity[0].copy(), tr.orientation[0].copy(), 1.0, 1.0, 1.0)
    return EstimatorInputs3D(s.inputs.imu, s.inputs.fixes, ini)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="3D simulator preview and strapdown drift.")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "sim3d_default.yaml")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "sim3d_preview")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    if args.trials < 1:
        ap.error("--trials must be >= 1")
    cfg = load_config3d(args.config)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    errors: dict[str, list[np.ndarray]] = {c: [] for c in CASES}
    first = None
    for i in range(args.trials):
        s = build_scenario3d(dataclasses.replace(cfg, seed=cfg.seed + i))
        for name, inp in ((CASES[0], _true_start(s)), (CASES[1], s.inputs)):
            h = run_strapdown(inp)
            errors[name].append(np.linalg.norm(h.position - s.truth.position, axis=1))
            if first is None and name == CASES[0]:
                first = (s, h)
    t = first[0].truth.t_ns / 1e9
    err = {k: np.array(v) for k, v in errors.items()}

    summary = {"trials": args.trials, "seeds": [cfg.seed, cfg.seed + args.trials - 1], "cases": {}}
    lines = [f"IMU-only (strapdown) position error, {args.trials} seeds (synthetic): median [5th, 95th pct]"]
    for name, e in err.items():
        rows = {}
        for ts in REPORT_TIMES_S:
            if ts <= t[-1]:
                k = int(np.searchsorted(t, ts))
                rows[f"{ts:g}s"] = _summary(e[:, k].tolist())
        summary["cases"][name] = rows
        txt = ", ".join(f"{k}: {v['median']:.2f} m [{v['p05']:.2f}, {v['p95']:.2f}]" for k, v in rows.items())
        lines.append(f"  {name}: {txt}")
    summary["provenance"] = _provenance(args.config, cfg.seed)
    (out / "drift.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))

    if not args.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.sim3d_plots import plot_sim3d_overview, plot_strapdown_drift

        s, h = first
        for name, fig in (("sim3d_overview.png", plot_sim3d_overview(s.truth, s.inputs.imu, s.inputs.fixes,
                                                                     h.position)),
                          ("strapdown_drift.png", plot_strapdown_drift(t, err, args.trials))):
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            print(f"wrote {out / name}")
    print(f"wrote {out / 'drift.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
