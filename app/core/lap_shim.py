"""SciPy-backed fallback shim for ``lap.lapjv`` when the C extension ``lap`` is absent.

``ultralytics`` trackers import ``lap`` and call ``lap.lapjv(cost_matrix,
extend_cost=True, cost_limit=thresh, return_cost=False)``. This module installs
a drop-in ``lap`` module backed by ``scipy.optimize.linear_sum_assignment`` if
``lap`` is not already importable in the active environment.
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Any, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)

_SHIM_VERSION = "0.5.12"


def lapjv(
    cost: Any,
    extend_cost: bool = False,
    cost_limit: float = np.inf,
    return_cost: bool = True,
) -> Union[Tuple[float, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Solve linear assignment problem using ``scipy.optimize.linear_sum_assignment``.

    Supports ``extend_cost`` and finite ``cost_limit`` thresholds compatible with
    the ``lap`` package interface used by ByteTrack and BoT-SORT in ``ultralytics``.
    """
    cost_arr = np.asarray(cost, dtype=np.float64)
    if cost_arr.ndim != 2:
        raise ValueError(f"Expected 2D cost matrix, got shape {cost_arr.shape}")

    n_rows, n_cols = cost_arr.shape
    x = np.full(n_rows, -1, dtype=np.int64)
    y = np.full(n_cols, -1, dtype=np.int64)

    if n_rows == 0 or n_cols == 0:
        return (0.0, x, y) if return_cost else (x, y)

    if not extend_cost and n_rows != n_cols and not np.isfinite(cost_limit):
        raise ValueError("Non-square cost matrix requires extend_cost=True")

    finite_mask = np.isfinite(cost_arr)
    max_finite = float(np.max(np.abs(cost_arr[finite_mask]))) if np.any(finite_mask) else 1.0
    limit_val = float(cost_limit) if np.isfinite(cost_limit) else 0.0
    big_sentinel = max(1e9, max_finite * 1e4 + abs(limit_val) * 100.0 + 1e6)

    clean_cost = np.where(finite_mask, cost_arr, big_sentinel)

    if np.isfinite(cost_limit):
        clean_cost = np.where(cost_arr <= cost_limit, clean_cost, big_sentinel)
        n_total = n_rows + n_cols
        ext = np.full((n_total, n_total), big_sentinel, dtype=np.float64)
        ext[:n_rows, :n_cols] = clean_cost
        half_limit = float(cost_limit) * 0.5
        for i in range(n_rows):
            ext[i, n_cols + i] = half_limit
        for j in range(n_cols):
            ext[n_rows + j, j] = half_limit
        ext[n_rows:, n_cols:] = 0.0
        row_ind, col_ind = linear_sum_assignment(ext)
    elif extend_cost or n_rows != n_cols:
        n_total = max(n_rows, n_cols)
        ext = np.zeros((n_total, n_total), dtype=np.float64)
        ext[:n_rows, :n_cols] = clean_cost
        if n_rows < n_total:
            ext[n_rows:, :n_cols] = big_sentinel * 0.1
        if n_cols < n_total:
            ext[:n_rows, n_cols:] = big_sentinel * 0.1
        row_ind, col_ind = linear_sum_assignment(ext)
    else:
        row_ind, col_ind = linear_sum_assignment(clean_cost)

    total_cost = 0.0
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if r >= n_rows or c >= n_cols:
            continue
        if not np.isfinite(cost_arr[r, c]):
            continue
        if np.isfinite(cost_limit) and cost_arr[r, c] > cost_limit:
            continue
        x[r] = c
        y[c] = r
        total_cost += float(cost_arr[r, c])

    return (total_cost, x, y) if return_cost else (x, y)


def install_lap_shim() -> bool:
    """Register a ``scipy``-backed ``lap`` module if real ``lap`` is missing."""
    existing = sys.modules.get("lap")
    if existing is not None and hasattr(existing, "lapjv") and hasattr(existing, "__version__"):
        return True

    try:
        import lap as real_lap  # type: ignore[import-not-found]

        if hasattr(real_lap, "lapjv") and hasattr(real_lap, "__version__"):
            return True
    except ImportError:
        pass

    shim = types.ModuleType("lap")
    shim.__version__ = _SHIM_VERSION  # type: ignore[attr-defined]
    shim.__is_shim__ = True  # type: ignore[attr-defined]
    shim.lapjv = lapjv  # type: ignore[attr-defined]
    sys.modules["lap"] = shim
    logger.info("Installed SciPy fallback shim for 'lap' (%s)", _SHIM_VERSION)
    return True


def is_lap_available() -> bool:
    """Return True if either native ``lap`` or the ``lap_shim`` can provide ``lapjv``."""
    try:
        return install_lap_shim()
    except Exception:
        return False
