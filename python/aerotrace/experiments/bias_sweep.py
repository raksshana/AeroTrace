"""Accelerometer-bias sweep: plain filter vs. bias-estimating filter.

The simulated accelerometer gets a constant bias ``b`` (m/s^2) along a fixed
direction. Three estimators see the same data:

* dead reckoning,
* the plain Kalman filter - state [p, v], white-noise model only, so it has
  no way to represent a bias, and
* the bias-estimating Kalman filter - state [p, v, b], which starts with a
  bias guess of 0 and learns the bias from position fixes.

This experiment measures, for each:

* accuracy - how much faster error grows during a position-fix outage, and
* consistency - whether the filter's reported uncertainty still describes
  its actual error (NEES ~ 4), or whether it becomes overconfident.

Usage::

    python -m aerotrace.experiments.bias_sweep --config configs/synthetic_outage.yaml \
        --bias 0 0.01 0.02 0.05 --trials 200

Design notes:

* **Common random numbers.** Every bias level uses the same seeds. Because
  the bias is a deterministic offset and the noise streams are independent
  (see ``simulation.scenario``), all levels see identical noise draws; the
  only thing that differs between levels is the bias itself.
* **No filter is told the bias.** ``FilterConfig`` is identical for all
  levels. Telling a filter the true bias would leak ground truth; the
  bias-estimating filter must learn it from the fixes.
* **Reported uncertainty does not depend on the bias.** In a linear Kalman
  filter, P depends only on F, Q, R, P0 and *when* measurements arrive - not
  on their values. So each filter reports exactly the same sigma at every
  bias level; only the actual error changes. The bias-estimating filter's
  sigma is larger because it honestly includes bias uncertainty.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from aerotrace.config import FilterConfig, ScenarioConfig, load_config, load_filter_config
from aerotrace.estimation import run_bias_kalman_filter, run_dead_reckoning, run_kalman_filter
from aerotrace.evaluation import (
    CHI2_2DOF_95,
    nees,
    position_errors,
    position_nees,
    position_sigma,
)
from aerotrace.experiments.run_2d import REPO_ROOT, _provenance, _summary
from aerotrace.simulation import build_scenario, outage_mask


def bias_vector(magnitude: float, direction_deg: float) -> tuple[float, float]:
    """Bias [bx, by] of the given magnitude, direction measured from east toward north."""
    th = np.deg2rad(direction_deg)
    return (float(magnitude * np.cos(th)), float(magnitude * np.sin(th)))


@dataclasses.dataclass
class _Accumulator:
    """Running per-timestep sums over seeds for one (bias level, estimator)."""

    n: int
    sum_sq_err: np.ndarray
    sum_nees: np.ndarray
    sum_bias_along: np.ndarray
    sigma: np.ndarray | None = None
    bias_sigma_along: np.ndarray | None = None

    @classmethod
    def new(cls, steps: int) -> "_Accumulator":
        return cls(n=0, sum_sq_err=np.zeros(steps), sum_nees=np.zeros(steps),
                   sum_bias_along=np.zeros(steps))


def run_bias_sweep(
    scenario_cfg: ScenarioConfig,
    filter_cfg: FilterConfig,
    magnitudes: list[float],
    direction_deg: float,
    trials: int,
) -> dict:
    """Run every bias level over seeds seed .. seed+trials-1.

    Returns a JSON-serializable dict with per-level summary statistics plus
    per-timestep ensemble arrays (under key ``"_ensemble"``, numpy arrays).
    """
    if not scenario_cfg.outages_s:
        raise ValueError("the bias sweep needs at least one outage window in the config")
    out_start, out_end = scenario_cfg.outages_s[0]

    levels = []
    ensemble: dict[str, np.ndarray] = {}
    t_ns = None
    for b in magnitudes:
        bias = bias_vector(b, direction_deg)
        acc = {"Dead reckoning": None, "Kalman filter": None, "Bias-estimating KF": None}
        u_dir = np.array(bias_vector(1.0, direction_deg))  # unit vector along the bias
        rows: dict[str, list[dict]] = {k: [] for k in acc}
        for i in range(trials):
            cfg = dataclasses.replace(
                scenario_cfg,
                seed=scenario_cfg.seed + i,
                imu=dataclasses.replace(scenario_cfg.imu, bias=bias),
            )
            s = build_scenario(cfg)
            if t_ns is None:
                t_ns = s.truth.t_ns
                in_out = outage_mask(t_ns, [(out_start, out_end)])
                k_in = np.flatnonzero(in_out)
                k0, k1 = k_in[0], k_in[-1]
            for est in (run_dead_reckoning(s.inputs, filter_cfg),
                        run_kalman_filter(s.inputs, filter_cfg),
                        run_bias_kalman_filter(s.inputs, filter_cfg)):
                e = position_errors(s.truth, est)
                ne = nees(s.truth, est)
                pne = position_nees(s.truth, est)
                a = acc[est.label] or _Accumulator.new(t_ns.size)
                a.n += 1
                a.sum_sq_err += e**2
                a.sum_nees += ne
                if a.sigma is None:
                    a.sigma = position_sigma(est)
                # Estimated bias (zero for estimators without a bias state).
                b_hat = est.x[:, 4:6] if est.x.shape[1] >= 6 else np.zeros((t_ns.size, 2))
                a.sum_bias_along += b_hat @ u_dir
                if a.bias_sigma_along is None and est.x.shape[1] >= 6:
                    a.bias_sigma_along = np.sqrt(np.einsum("i,nij,j->n", u_dir, est.P[:, 4:6, 4:6], u_dir))
                acc[est.label] = a
                # Error decomposition at outage end, ignoring noise during the outage:
                # e(T) ~ e_p(start) + e_v(start) T + 1/2 (b - b_hat(start)) T^2  (vector form).
                # The estimator subtracts b_hat, so only the residual bias drives drift.
                ex = est.x[:, :4] - np.c_[s.truth.position, s.truth.velocity]
                T = (t_ns[k1] - t_ns[k0]) / 1e9
                residual_bias = np.asarray(bias) - b_hat[k0]
                predicted = ex[k0, :2] + ex[k0, 2:] * T + 0.5 * residual_bias * T**2
                rows[est.label].append({
                    "rmse_nominal_m": float(np.sqrt(np.mean(e[~in_out] ** 2))),
                    "rmse_outage_m": float(np.sqrt(np.mean(e[in_out] ** 2))),
                    "error_at_outage_start_m": float(e[k0]),
                    "error_at_outage_end_m": float(e[k1]),
                    "outage_drift_m": float(e[k1] - e[k0]),
                    "velocity_error_at_outage_start_mps": float(np.linalg.norm(ex[k0, 2:])),
                    "residual_bias_at_outage_start_mps2": float(np.linalg.norm(residual_bias)),
                    "predicted_error_at_outage_end_m": float(np.linalg.norm(predicted)),
                    "endpoint_error_m": float(e[-1]),
                    "mean_nees_nominal": float(ne[~in_out].mean()),
                    "mean_nees_outage": float(ne[in_out].mean()),
                    "nees_at_outage_end": float(ne[k1]),
                    "containment_95_outage": float(np.mean(pne[in_out] <= CHI2_2DOF_95)),
                })
        level = {
            "bias_magnitude_mps2": b,
            "bias_vector_mps2": list(bias),
            # Pure-bias drift over the outage if velocity were perfect at its start.
            "theory_half_b_T2_m": 0.5 * b * ((t_ns[k1] - t_ns[k0]) / 1e9) ** 2,
            "estimators": {},
        }
        for label, a in acc.items():
            stats = {key: _summary([r[key] for r in rows[label]]) for key in rows[label][0]}
            stats["reported_sigma_at_outage_end_m"] = float(a.sigma[k1])
            level["estimators"][label] = stats
            tag = f"b{b:g}_{label.lower().replace(' ', '_')}"
            ensemble[f"{tag}_rms_error"] = np.sqrt(a.sum_sq_err / a.n)
            ensemble[f"{tag}_mean_nees"] = a.sum_nees / a.n
            ensemble[f"{tag}_sigma"] = a.sigma
            ensemble[f"{tag}_mean_bias_along"] = a.sum_bias_along / a.n
            if a.bias_sigma_along is not None:
                ensemble[f"{tag}_bias_sigma_along"] = a.bias_sigma_along
        levels.append(level)

    ensemble["t_ns"] = t_ns
    return {
        "bias_direction_deg": direction_deg,
        "trials": trials,
        "seeds": [scenario_cfg.seed, scenario_cfg.seed + trials - 1],
        "outage_s": [out_start, out_end],
        "levels": levels,
        "_ensemble": ensemble,
    }


def format_sweep(result: dict) -> str:
    lines = [
        f"Bias sweep, {result['trials']} seeds per level, outage {result['outage_s']} s, "
        f"bias direction {result['bias_direction_deg']:g}° from east (synthetic data)",
        "mean ± std across seeds; no filter is told the bias",
    ]
    for label, note in (("Kalman filter", "plain [p, v]; does not model bias"),
                        ("Bias-estimating KF", "[p, v, b]; learns bias from fixes")):
        lines += [
            "",
            f"{label} ({note})",
            f"{'bias m/s²':>10}{'resid. bias':>12}{'vel err@start':>15}{'predicted m':>13}"
            f"{'err@out-end m':>17}{'σ@out-end m':>13}{'RMSE w/ fixes':>15}"
            f"{'NEES outage':>15}{'in95% outage':>14}",
        ]
        for lv in result["levels"]:
            k = lv["estimators"][label]
            f = lambda key: f"{k[key]['mean']:.2f}±{k[key]['std']:.2f}"  # noqa: E731
            lines.append(
                f"{lv['bias_magnitude_mps2']:>10g}"
                f"{k['residual_bias_at_outage_start_mps2']['mean']:>12.4f}"
                f"{k['velocity_error_at_outage_start_mps']['mean']:>15.3f}"
                f"{k['predicted_error_at_outage_end_m']['mean']:>13.2f}"
                f"{f('error_at_outage_end_m'):>17}{k['reported_sigma_at_outage_end_m']:>13.2f}"
                f"{f('rmse_nominal_m'):>15}{f('mean_nees_outage'):>15}"
                f"{k['containment_95_outage']['mean']:>14.3f}"
            )
    lines += ["", "Dead reckoning endpoint error (t = end):"]
    for lv in result["levels"]:
        d = lv["estimators"]["Dead reckoning"]["endpoint_error_m"]
        lines.append(f"{lv['bias_magnitude_mps2']:>10g}  {d['mean']:.1f} ± {d['std']:.1f} m")
    lines.append("resid. bias = |b - b_hat| at outage start (b_hat = 0 for the plain filter).")
    lines.append("predicted = |e_p(start) + e_v(start)·T + ½·(b - b_hat)·T²| (per seed, then averaged).")
    lines.append("NEES ≈ 4 and in95% ≈ 0.95 mean the reported uncertainty is honest.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Accelerometer-bias sweep: plain vs. bias-estimating filter.")
    ap.add_argument("--config", type=Path, required=True, help="scenario YAML (must contain an outage)")
    ap.add_argument("--bias", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.05],
                    help="bias magnitudes in m/s^2 (default: 0 0.01 0.02 0.05)")
    ap.add_argument("--direction-deg", type=float, default=30.0,
                    help="bias direction, degrees from east toward north (default 30)")
    ap.add_argument("--trials", type=int, default=200, help="seeds per bias level (default 200)")
    ap.add_argument("--output", type=Path, default=None,
                    help="output directory (default: results/bias_sweep)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    if args.trials < 1 or any(b < 0 for b in args.bias):
        ap.error("--trials must be >= 1 and bias magnitudes >= 0")

    scenario_cfg = load_config(args.config)
    filter_cfg = load_filter_config(args.config)
    out = args.output or (REPO_ROOT / "results" / "bias_sweep")
    out.mkdir(parents=True, exist_ok=True)

    result = run_bias_sweep(scenario_cfg, filter_cfg, sorted(args.bias), args.direction_deg, args.trials)
    ensemble = result.pop("_ensemble")
    result["provenance"] = _provenance(args.config, scenario_cfg.seed)
    result["filter"] = dataclasses.asdict(filter_cfg)
    (out / "sweep.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / "ensemble.npz", **ensemble)
    print(format_sweep(result))

    if not args.no_plots:
        import matplotlib.pyplot as plt

        from aerotrace.visualization.bias_plots import (
            plot_bias_comparison,
            plot_bias_estimate,
            plot_bias_summary,
            plot_bias_timeseries,
        )

        for name, fig in (("bias_timeseries.png", plot_bias_timeseries(result, ensemble)),
                          ("bias_summary.png", plot_bias_summary(result)),
                          ("bias_comparison.png", plot_bias_comparison(result, ensemble)),
                          ("bias_estimate.png", plot_bias_estimate(result, ensemble))):
            fig.savefig(out / name, dpi=150)
            plt.close(fig)
            print(f"wrote {out / name}")
    print(f"wrote {out / 'sweep.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
