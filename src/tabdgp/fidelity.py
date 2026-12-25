"""fidelity.py defines how two samples of summary vectors are compared.

A sample is an array (s datasets with p summary statistics).
The two-sample tests score each axis on its pooled ranks.
The classifier two-sample test (C2ST) and distances test their statistic against BayesVet's
permutation null.
Paired draws (s draws at the schema of each of t real tables) are compared with their own real table.
A table's reach is measured on ranks among the real tables of other sources.

pipeline:
---------
two samples, (s, p) each
-> each axis coded on the pooled ranks (a missing value at −1)        _rank_pooled
-> the statistic on the samples, against its permutation null         c2st, distances
-> the share of one sample inside the other's band                    containment

real tables (t, p) and their paired draws (t, s, p)
-> each real table's rank among its draws, per axis                   recall, _rank_paired
-> each table's reach, each axis ranked among the real tables
   of other sources                                                   precision, _measure_reach
-> the share of the draws within their real table's reach             _rank_paired
"""

from __future__ import annotations

from functools import partial

import numpy as np
from bayesvet import agreement, nulls
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

# =====================================================================================
# the comparisons
# =====================================================================================


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Containment:
    """The share of one sample's rows inside the other's band, per axis and on every axis."""

    per_axis: np.ndarray  # (p,)
    every_axis: float


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Recall:
    """Each real table's rank among its paired draws, per axis."""

    ranks: np.ndarray  # (t, p), NaN where a table is not ranked on an axis

    @property
    def tables(self) -> np.ndarray:
        """How many tables are ranked on each axis."""
        return np.sum(~np.isnan(self.ranks), axis=0)  # (p,)

    @property
    def outside(self) -> np.ndarray:
        """How many tables lie below or above every one of their draws, on each axis."""
        return np.sum((self.ranks == 0) | (self.ranks == 1), axis=0)  # (p,)

    @property
    def mean_rank(self) -> np.ndarray:
        """The mean rank on each axis (NaN where no table is ranked)."""
        with np.errstate(invalid='ignore'):
            return np.nansum(self.ranks, axis=0) / self.tables  # (p,)


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Precision:
    """The share of each real table's draws within its reach (a tied draw counts half)."""

    per_table: np.ndarray  # (t,)

    @property
    def share(self) -> float:
        """The share of all draws within their real table's reach."""
        return float(self.per_table.mean())


# =====================================================================================
# the tests
# =====================================================================================
# -------------------------------------------------------------------------------------
# the two-sample test
# -------------------------------------------------------------------------------------


def c2st(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, permutations: int = 200
) -> nulls.Comparison:
    """A random forest's AUC in telling two samples apart (BayesVet's C2ST)."""
    # BayesVet refuses a missing value, so the forest reads each axis's codes,
    # which rank a missing value below every observed one
    ranks, labels = _rank_pooled(a, b)
    score_forest = partial(agreement.c2st, rng=rng)
    return _compare(score_forest, ranks[labels == 0], ranks[labels == 1], rng, permutations)


def _compare(
    metric: nulls.Metric,
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    permutations: int,
) -> nulls.Comparison:
    """The metric against BayesVet's permutation null, given the pair as a batch of one."""
    batch = nulls.permutation_null(metric, a[None], b[None], rng, permutations)
    return nulls.Comparison(statistic=batch.statistic[0], null=batch.null[:, 0])


def _rank_pooled(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ranks all values per axis by (r − 1/2)/N,
    where r is a value's rank among the N observed values of both samples.
    Tied values get their average rank. Missingness is denoted with −1.
    """
    pooled = np.concatenate([a, b])  # (s, p)
    labels = np.repeat([0, 1], [len(a), len(b)])  # (s,)
    ranks = _rank_among(pooled, pooled)  # (s, p)
    ranks[np.isnan(ranks)] = -1.0
    return ranks, labels


def _rank_among(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Each value's share of the reference's values below it, per axis (a tie counts half).
    It is NaN where the value is missing or the reference shows no value on its axis.
    """
    ranks = np.full(values.shape, np.nan)  # (n, p)
    for axis in range(values.shape[1]):
        ordered = np.sort(reference[~np.isnan(reference[:, axis]), axis])
        # an axis the reference does not show leaves the values unranked
        if len(ordered) == 0:
            continue
        shown = ~np.isnan(values[:, axis])
        below = np.searchsorted(ordered, values[shown, axis], side='left')
        at_or_below = np.searchsorted(ordered, values[shown, axis], side='right')
        ranks[shown, axis] = (below + at_or_below) / 2 / len(ordered)
    return ranks  # (n, p)


# -------------------------------------------------------------------------------------
# the distance per axis
# -------------------------------------------------------------------------------------


def distances(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, permutations: int = 200
) -> nulls.Comparison:
    """The Wasserstein-1 distance per axis between two samples' ranks."""
    return _compare(_measure_wasserstein, a, b, rng, permutations)


def _measure_wasserstein(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The area between two samples' empirical distribution functions on their pooled ranks
    (separately per axis).
    """
    # BayesVet passes the pair as a batch of one
    ranks, labels = _rank_pooled(a[0], b[0])
    order = np.argsort(ranks, axis=0)  # (s, p)
    ordered_ranks = np.take_along_axis(ranks, order, axis=0)  # (s, p)
    ordered_labels = labels[order]  # (s, p)
    cdf_a = np.cumsum(ordered_labels == 0, axis=0) / np.sum(labels == 0)  # (s, p)
    cdf_b = np.cumsum(ordered_labels == 1, axis=0) / np.sum(labels == 1)  # (s, p)
    delta = np.abs(cdf_a - cdf_b)[:-1]  # (s − 1, p)
    gaps = np.diff(ordered_ranks, axis=0)  # (s − 1, p)
    return np.sum(delta * gaps, axis=0)[None]  # (1, p)


# -------------------------------------------------------------------------------------
# the containment
# -------------------------------------------------------------------------------------


def containment(
    sample: np.ndarray, reference: np.ndarray, band: tuple[float, float] = (1, 99)
) -> Containment:
    """The share of `sample`'s rows inside `reference`'s percentile `band` per axis.
    It compares two unpaired samples (paired draws are read by `recall` and `precision`).
    """
    ranks, labels = _rank_pooled(sample, reference)
    sample_ranks = ranks[labels == 0]  # (s, p)
    reference_ranks = ranks[labels == 1]  # (s, p)
    # the band ends at observed values ('nearest') -> ranks and raw values agree on which rows are inside
    low, high = np.percentile(reference_ranks, band, axis=0, method='nearest')  # (p,)
    inside = (low <= sample_ranks) & (sample_ranks <= high)  # (s, p)
    per_axis = inside.mean(axis=0)  # (p,)
    every_axis = float(inside.all(axis=1).mean())
    return Containment(per_axis=per_axis, every_axis=every_axis)


# -------------------------------------------------------------------------------------
# the recall on paired draws
# -------------------------------------------------------------------------------------


def recall(real: np.ndarray, draws: np.ndarray) -> Recall:
    """Ranks each real table (t, p) among its own draws (t, s, p), per axis."""
    ranks = _rank_paired(real, draws)
    return Recall(ranks=ranks)


def _rank_paired(real: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """A real value's rank is the share of its draws below it (a tied draw counts half)."""
    value = real[:, None]  # (t, 1, p)
    below = np.sum(draws < value, axis=1)  # (t, p)
    tied = np.sum(draws == value, axis=1)  # (t, p)
    # a draw that lacks the axis is not counted
    shown = np.sum(~np.isnan(draws), axis=1)  # (t, p)
    # unranked where the real table or every draw lacks the axis
    ranked = ~np.isnan(real) & (shown > 0)  # (t, p)
    ranks = np.full(real.shape, np.nan)
    ranks[ranked] = (below[ranked] + tied[ranked] / 2) / shown[ranked]
    return ranks  # (t, p)


# -------------------------------------------------------------------------------------
# the precision on paired draws
# -------------------------------------------------------------------------------------


def precision(
    real: np.ndarray, draws: np.ndarray, sources: np.ndarray, neighbors: int = 5
) -> Precision:
    """The share of the draws (t, s, p) that lie at least as near to the real tables (t, p)
    as their own real table does. A table's own source (t,) is left out of its neighbors.
    """
    t, s, _ = draws.shape
    # the tables of the largest source have the fewest neighbors
    _, source_sizes = np.unique(sources, return_counts=True)
    fewest_others = t - int(source_sizes.max())
    if fewest_others < neighbors:
        raise ValueError(
            f'a source leaves {fewest_others} real tables of other sources, '
            f'fewer than the {neighbors} neighbors'
        )

    reaches = np.empty((t, 1 + s))  # the real table's reach first, then its draws'
    # one real table and its draws at a time, since all gaps at once would not fit in memory
    for table in range(t):
        others = real[sources != sources[table]]  # (others, p)
        pair = np.concatenate([real[[table]], draws[table]])  # (1 + s, p)
        reaches[table] = _measure_reach(pair, others, neighbors)
    # a draw within reach lies below its real table on the reach, read as a single axis
    per_table = _rank_paired(reaches[:, :1], reaches[:, 1:, None])[:, 0]
    return Precision(per_table=per_table)


def _measure_reach(tables: np.ndarray, others: np.ndarray, neighbors: int) -> np.ndarray:
    """Each table's mean distance to its nearest `others`
    (a distance is the mean absolute difference over the axes, each ranked among the `others`).
    """
    codes = _rank_among(tables, others)  # (tables, p)
    other_codes = _rank_among(others, others)  # (others, p)
    gaps = np.abs(codes[:, None] - other_codes[None])  # (tables, others, p)
    # an axis only one of two tables shows costs the largest gap between two ranks,
    # and an axis neither shows costs 0
    shown = ~np.isnan(tables)[:, None]  # (tables, 1, p)
    other_shown = ~np.isnan(others)[None]  # (1, others, p)
    gaps[shown != other_shown] = 1.0
    gaps[~shown & ~other_shown] = 0.0
    apart = gaps.mean(axis=2)  # (tables, others)
    nearest = np.sort(apart, axis=1)[:, :neighbors]  # (tables, neighbors)
    return nearest.mean(axis=1)  # (tables,)
