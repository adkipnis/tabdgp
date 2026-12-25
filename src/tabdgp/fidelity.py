"""fidelity.py defines how two samples of summary vectors are compared.

A sample is an array (s datasets with p summary statistics).
Each test scores each axis on its pooled ranks.
The classifier two-sample test (C2ST) and distances test their statistic against BayesVet's
permutation null.

pipeline:
---------
two samples, (s, p) each
-> each axis coded on the pooled ranks (a missing value at −1)        _rank_pooled
-> the statistic on the samples, against its permutation null         c2st, distances
-> the share of one sample inside the other's band                    containment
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
    ranks = np.full(pooled.shape, -1.0)  # (s, p)
    for axis in range(pooled.shape[1]):
        observed = ~np.isnan(pooled[:, axis])
        values = pooled[observed, axis]
        ordered = np.sort(values)
        below = np.searchsorted(ordered, values, side='left')
        at_or_below = np.searchsorted(ordered, values, side='right')
        ranks[observed, axis] = (below + at_or_below) / 2 / len(values)
    return ranks, labels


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
    It reads as the precision if the registry is the `reference`, and as the recall otherwise.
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
