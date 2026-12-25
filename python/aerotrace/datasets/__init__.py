"""Dataset layer: loaders for real recordings and their conversion to estimator runs.

Real data enters AeroTrace only here, so frame and unit conversions happen
once, at the boundary. Reference trajectories are evaluation data and never
reach an estimator.
"""
