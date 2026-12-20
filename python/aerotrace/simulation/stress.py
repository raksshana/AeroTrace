"""Deliberate stress perturbations applied to an already-built scenario.

**Outlier burst.** Real gross GNSS errors (e.g. a reflected signal near a
building) tend to persist for several seconds with a similar offset, unlike
the independent per-fix outliers of ``inject_outliers``. A burst adds the
*same* offset vector to ``count`` consecutive received fixes. A burst of
moderate offsets early in a run, while the velocity estimate is still
uncertain, is what triggers innovation-gate lockout, so this is the stress
test for lockout fixes. Magnitude, timing and length are assumptions, not
measured GNSS statistics.

The offset direction is drawn from the scenario's dedicated ``stress``
random stream, so it is reproducible and independent of all other noise.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from aerotrace.simulation.scenario import make_rngs
from aerotrace.types import NS_PER_S, EstimatorInputs, PositionFixStream, Scenario


def add_outlier_burst(scenario: Scenario, start_s: float, count: int, magnitude_m: float) -> Scenario:
    """Return a copy of ``scenario`` with an outlier burst.

    The first ``count`` *received* fixes at or after ``start_s`` get an extra
    offset of length ``magnitude_m`` (m) in one random direction. They are
    marked in ``fix_is_outlier`` (evaluation only).
    """
    if count < 1 or magnitude_m < 0 or start_s < 0:
        raise ValueError("need count >= 1, magnitude_m >= 0, start_s >= 0")
    angle = make_rngs(scenario.seed)["stress"].uniform(0.0, 2.0 * np.pi)
    offset = magnitude_m * np.array([np.cos(angle), np.sin(angle)])

    all_t = scenario.all_fixes.t_ns
    cand = np.flatnonzero(scenario.fix_available & (all_t >= round(start_s * NS_PER_S)))
    if cand.size < count:
        raise ValueError("not enough received fixes after start_s for the burst")
    burst = cand[:count]

    pos = np.array(scenario.all_fixes.position)
    pos[burst] += offset
    all_fixes = PositionFixStream(all_t.copy(), pos)
    received = PositionFixStream(all_t[scenario.fix_available].copy(), pos[scenario.fix_available])
    is_out = (np.zeros(all_t.size, dtype=bool) if scenario.fix_is_outlier is None
              else np.array(scenario.fix_is_outlier))
    is_out[burst] = True
    return dataclasses.replace(
        scenario,
        all_fixes=all_fixes,
        inputs=EstimatorInputs(scenario.inputs.imu, received, scenario.inputs.initial),
        fix_is_outlier=is_out,
    )
