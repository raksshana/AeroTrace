"""Simulation layer: ground truth, synthetic sensors, outages, initialization.

Nothing in this package depends on the estimation, evaluation or
visualization layers.
"""

from aerotrace.simulation.outages import apply_outages, outage_mask
from aerotrace.simulation.scenario import build_scenario, make_rngs
from aerotrace.simulation.sensors import simulate_accelerometer, simulate_position_fixes
from aerotrace.simulation.trajectory import AnalyticTrajectory, make_time_grid

__all__ = [
    "AnalyticTrajectory",
    "apply_outages",
    "build_scenario",
    "make_rngs",
    "make_time_grid",
    "outage_mask",
    "simulate_accelerometer",
    "simulate_position_fixes",
]
