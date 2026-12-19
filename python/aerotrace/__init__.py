"""AeroTrace: resilient aerial navigation and sensor fusion testbed.

Package layout (each layer depends only on the layers above it):

    types          shared, unit-documented data containers
    config         YAML scenario configuration -> validated dataclasses
    simulation     ground truth, synthetic sensors, outages, initialization
    estimation     dead reckoning and the linear Kalman filter
    evaluation     metrics computed against ground truth
    visualization  Matplotlib figures
    experiments    end-to-end runners that wire the layers together

Conventions used throughout:
    * Frame: local, right-handed 2D world frame, x = east, y = north.
    * Units: SI. Positions in m, velocities in m/s, accelerations in m/s^2.
    * Time: stored as integer nanoseconds (``t_ns``) so timestamps compare
      exactly; converted to float seconds only where arithmetic needs it.
"""

__version__ = "0.1.0"
