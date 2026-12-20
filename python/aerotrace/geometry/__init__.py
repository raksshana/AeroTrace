"""Geometry layer: 3D rotations (quaternions, rotation matrices, axis-angle).

Pure NumPy, no dependencies on any other AeroTrace layer, so the simulator,
the estimators and the evaluation code can all use the same tested
conventions. See ``rotations.py`` for the conventions.
"""

from aerotrace.geometry.rotations import (
    integrate_body_rate,
    quat_angle_between,
    quat_canonical,
    quat_conjugate,
    quat_exp,
    quat_from_axis_angle,
    quat_from_euler,
    quat_from_rotmat,
    quat_identity,
    quat_log,
    quat_multiply,
    quat_normalize,
    quat_to_euler,
    quat_to_rotmat,
    rotate,
    skew,
)

__all__ = [
    "integrate_body_rate",
    "quat_angle_between",
    "quat_canonical",
    "quat_conjugate",
    "quat_exp",
    "quat_from_axis_angle",
    "quat_from_euler",
    "quat_from_rotmat",
    "quat_identity",
    "quat_log",
    "quat_multiply",
    "quat_normalize",
    "quat_to_euler",
    "quat_to_rotmat",
    "rotate",
    "skew",
]
