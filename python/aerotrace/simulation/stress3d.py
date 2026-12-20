"""3D stress perturbation: an outlier burst on consecutive position fixes.

Same idea and rationale as the 2D ``stress.py``: persistent multipath-like
errors give several consecutive fixes the *same* offset. The offset is
horizontal (random azimuth from the scenario's ``stress`` stream) with
length ``magnitude_m``; burst timing, length and size are assumptions.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from aerotrace.simulation.scenario3d import make_rngs3d
from aerotrace.types import NS_PER_S
from aerotrace.types3d import EstimatorInputs3D, PositionFixStream3D, Scenario3D


def add_outlier_burst3d(scenario: Scenario3D, start_s: float, count: int, magnitude_m: float) -> Scenario3D:
    """Copy of ``scenario`` where the first ``count`` received fixes at or after
    ``start_s`` get one common horizontal offset of length ``magnitude_m``."""
    if count < 1 or magnitude_m < 0 or start_s < 0:
        raise ValueError("need count >= 1, magnitude_m >= 0, start_s >= 0")
    az = make_rngs3d(scenario.seed)["stress"].uniform(0.0, 2.0 * np.pi)
    offset = magnitude_m * np.array([np.cos(az), np.sin(az), 0.0])
    t = scenario.all_fixes.t_ns
    cand = np.flatnonzero(scenario.fix_available & (t >= round(start_s * NS_PER_S)))
    if cand.size < count:
        raise ValueError("not enough received fixes after start_s for the burst")
    burst = cand[:count]
    pos = np.array(scenario.all_fixes.position)
    pos[burst] += offset
    avail = scenario.fix_available
    is_out = (np.zeros(t.size, dtype=bool) if scenario.fix_is_outlier is None
              else np.array(scenario.fix_is_outlier))
    is_out[burst] = True
    return dataclasses.replace(
        scenario,
        all_fixes=PositionFixStream3D(t.copy(), pos),
        inputs=EstimatorInputs3D(scenario.inputs.imu, PositionFixStream3D(t[avail].copy(), pos[avail]),
                                 scenario.inputs.initial),
        fix_is_outlier=is_out,
    )
