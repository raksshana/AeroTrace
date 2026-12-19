"""Outage injection tests: window boundaries and removal semantics."""

from __future__ import annotations

import numpy as np

from aerotrace.simulation.outages import apply_outages, outage_mask
from aerotrace.types import PositionFixStream

S = 1_000_000_000


def _fixes(n: int = 11) -> PositionFixStream:
    t_ns = np.arange(n, dtype=np.int64) * S  # 0, 1, ..., n-1 s
    pos = np.column_stack([np.arange(n, dtype=float), -np.arange(n, dtype=float)])
    return PositionFixStream(t_ns=t_ns, position=pos)


def test_no_windows_keeps_everything() -> None:
    fixes = _fixes()
    kept, mask = apply_outages(fixes, [])
    assert mask.all()
    np.testing.assert_array_equal(kept.t_ns, fixes.t_ns)


def test_window_is_half_open() -> None:
    """[3, 6) drops fixes at 3, 4, 5 s; keeps the fix exactly at 6 s."""
    kept, mask = apply_outages(_fixes(), [(3.0, 6.0)])
    np.testing.assert_array_equal(kept.t_ns // S, [0, 1, 2, 6, 7, 8, 9, 10])
    np.testing.assert_array_equal(np.flatnonzero(~mask), [3, 4, 5])


def test_multiple_windows_and_window_past_end() -> None:
    kept, _ = apply_outages(_fixes(), [(1.0, 2.0), (8.5, 100.0)])
    np.testing.assert_array_equal(kept.t_ns // S, [0, 2, 3, 4, 5, 6, 7, 8])


def test_kept_fixes_are_unaltered_copies() -> None:
    fixes = _fixes()
    kept, mask = apply_outages(fixes, [(2.0, 4.0)])
    np.testing.assert_array_equal(kept.position, fixes.position[mask])
    assert not np.shares_memory(kept.position, fixes.position)


def test_mask_uses_exact_integer_comparison() -> None:
    """A fix 1 ns before the window start must survive; one at the start must not."""
    t_ns = np.array([5 * S - 1, 5 * S, 7 * S - 1, 7 * S], dtype=np.int64)
    np.testing.assert_array_equal(outage_mask(t_ns, [(5.0, 7.0)]), [False, True, True, False])
