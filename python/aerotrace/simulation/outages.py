"""Offline position-fix outage injection.

An outage is a time window ``[start, end)`` (seconds) during which the
position sensor delivers nothing. Fixes inside a window are **removed** from
the stream the estimator receives - they are not flagged, zeroed or NaN'd -
so an estimator cannot accidentally use them. A separate boolean mask over
the original fixes is returned for plotting and evaluation only.

Half-open windows: a fix exactly at ``start`` is dropped, a fix exactly at
``end`` is kept. This makes back-to-back windows unambiguous.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from aerotrace.types import NS_PER_S, PositionFixStream


def outage_mask(
    t_ns: NDArray[np.int64], windows_s: Sequence[tuple[float, float]]
) -> NDArray[np.bool_]:
    """Return a bool mask, True where ``t_ns`` falls inside any outage window."""
    inside = np.zeros(t_ns.shape, dtype=bool)
    for start_s, end_s in windows_s:
        # Convert window edges to integer ns once, then compare exactly.
        start_ns = round(start_s * NS_PER_S)
        end_ns = round(end_s * NS_PER_S)
        inside |= (t_ns >= start_ns) & (t_ns < end_ns)
    return inside


def apply_outages(
    fixes: PositionFixStream, windows_s: Sequence[tuple[float, float]]
) -> tuple[PositionFixStream, NDArray[np.bool_]]:
    """Remove fixes that fall inside outage windows.

    Returns:
        (available_fixes, available_mask) where ``available_mask[i]`` is True
        if ``fixes[i]`` was kept.
    """
    available = ~outage_mask(fixes.t_ns, windows_s)
    available.setflags(write=False)
    kept = PositionFixStream(
        t_ns=fixes.t_ns[available].copy(),
        position=fixes.position[available].copy(),
    )
    return kept, available
