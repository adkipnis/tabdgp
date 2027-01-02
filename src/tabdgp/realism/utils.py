"""utils.py defines how we rank tables on each axis (i.e. on each statistic that summarizes a table,
see `summary.py`).
"""

from __future__ import annotations

import numpy as np


def rank_among(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Returns the rank of each value on its axis: the share of the reference's values below it (a
    tie counts half). NaN if the value is missing, or if no table of the reference shows the axis.
    """
    ranks = np.full(values.shape, np.nan)  # (tables, p)
    for axis in range(values.shape[1]):
        ordered = np.sort(reference[~np.isnan(reference[:, axis]), axis])
        if len(ordered) == 0:
            continue
        shown = ~np.isnan(values[:, axis])
        below = np.searchsorted(ordered, values[shown, axis], side='left')
        at_or_below = np.searchsorted(ordered, values[shown, axis], side='right')
        ranks[shown, axis] = (below + at_or_below) / 2 / len(ordered)
    return ranks  # (tables, p)
