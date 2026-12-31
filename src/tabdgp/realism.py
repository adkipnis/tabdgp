"""realism.py defines how two samples of summary vectors are compared.

A sample is an array (s datasets with p summary statistics).
The two-sample test and the distances read each axis on its pooled ranks.
The classifier two-sample test (C2ST) never splits a source, neither in its folds nor in its
permutation null.
Paired draws (s draws at the schema of each of t real tables) are compared with their own real table.
A table's reach is measured on ranks among the real tables of other sources.
Four measures read the paired draws: the bias and the dispersion per axis, the diversity and the
fidelity over all axes at once.
Each is 0 if the draws are as good as the real table itself, and one tolerance judges them all.

pipeline:
---------
two samples, (s, p) each
-> each axis coded on the pooled ranks (a missing value at −1)        _rank_pooled
-> how well a random forest tells the samples apart, against its
   permutation null                                                   c2st
-> the distance between the samples, per axis                         distances
-> the share of one sample inside the other's band                    containment

real tables (t, p) and their paired draws (t, s, p)
-> each real table's rank among its draws, per axis                   rank_tables, _rank_paired
-> each table's reach, each axis ranked among the real tables
   of other sources                                                   _measure_reach
-> the share of the draws within their real table's reach             measure_fidelity
-> each real table's distance to its nearest draws, ranked among
   each draw's distance to its nearest other draws                    measure_diversity
-> the bias, the dispersion, the diversity and the fidelity, each
   with an interval over resampled sources and a verdict              Judgment, _judge
-> all four, read in their order                                      judge
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
from bayesvet import agreement, correctness, nulls
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# a rank among fewer draws reads as too narrow
FEWEST_DRAWS = 20
# an axis ranked on fewer real tables gets no verdict, since even a perfect generator fails there
# too often
FEWEST_TABLES = 30
# the most that a measure may lie from 0. on all 44 axes, the fidelity of draws 1.25 to 1.5 times as
# wide as the real tables lies about there, and so does the diversity of draws 0.9 times as wide
TOLERANCE = 0.10
NEIGHBORS = 3  # that the diversity and the fidelity read
RESAMPLINGS = 4000
FOLDS = 5  # of the two-sample test, as in BayesVet

# the dispersion of an axis that fails on the bias is unread
Verdict = Literal['pass', 'fail', 'undetermined', 'unread']

# =====================================================================================
# the comparisons
# =====================================================================================


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Containment:
    """The share of one sample's rows inside the other's band, per axis and on every axis."""

    per_axis: np.ndarray  # (p,)
    every_axis: float


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Judgment:
    """A measure on each axis (a joint measure counts as one axis), its 95 % interval over
    resampled sources and its verdict.
    """

    estimate: np.ndarray  # (p,)
    low: np.ndarray  # (p,)
    high: np.ndarray  # (p,)
    verdict: np.ndarray  # (p,), each a Verdict


@pydantic_dataclass(frozen=True)
class Judgments:
    """The four measures of a generator's paired draws, in the order in which they are read."""

    bias: Judgment
    dispersion: Judgment
    diversity: Judgment  # on the axes whose bias does not fail
    fidelity: Judgment


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Ranks:
    """Each real table's rank among its paired draws, per axis."""

    ranks: np.ndarray  # (t, p), NaN where a table is not ranked on an axis

    @property
    def tables(self) -> np.ndarray:
        """How many tables are ranked on each axis."""
        return np.sum(~np.isnan(self.ranks), axis=0)  # (p,)

    @property
    def mean_rank(self) -> np.ndarray:
        """The mean rank on each axis (NaN where no table is ranked)."""
        with np.errstate(invalid='ignore'):
            return np.nansum(self.ranks, axis=0) / self.tables  # (p,)

    @property
    def bias(self) -> np.ndarray:
        """1/2 minus the mean rank on each axis
        (negative if the draws are too low, positive if they are too high).
        """
        return 0.5 - self.mean_rank  # (p,)

    @property
    def dispersion(self) -> np.ndarray:
        """The ranks' coverage error on each axis
        (negative if the draws are too narrow, positive if they are too wide).
        """
        return correctness.coverage_error(self.ranks)  # (p,)

    @property
    def pit_distance(self) -> np.ndarray:
        """The area between the ranks' distribution function and the diagonal, on each axis."""
        # BayesVet compares two samples, so an even grid stands in for the uniform distribution
        grid = (np.arange(1000) + 0.5) / 1000
        measured = np.full(self.ranks.shape[1], np.nan)  # (p,)
        for axis in range(self.ranks.shape[1]):
            ranks = self.ranks[:, axis]
            ranked = ranks[~np.isnan(ranks)]
            if len(ranked) > 0:
                distance = agreement.pit_distance(grid[None, :, None], ranked[None, :, None])
                measured[axis] = distance.item()
        return measured  # (p,)

    def judge(self, sources: np.ndarray, rng: np.random.Generator) -> tuple[Judgment, Judgment]:
        """The bias, and the dispersion where the bias does not fail."""
        bias = self.judge_bias(sources, rng)
        dispersion = self.judge_dispersion(sources, rng)
        # a large shift also looks too narrow
        verdict = np.where(bias.verdict == 'fail', 'unread', dispersion.verdict)
        return bias, replace(dispersion, verdict=verdict)

    def judge_bias(self, sources: np.ndarray, rng: np.random.Generator) -> Judgment:
        """The bias passes within the tolerance on both sides."""
        return _judge(0.5 - self.ranks, sources, rng, lower=-TOLERANCE, upper=TOLERANCE)

    def judge_dispersion(self, sources: np.ndarray, rng: np.random.Generator) -> Judgment:
        """The dispersion fails only draws that are too narrow.
        Read it only where the bias does not fail, since a large shift looks too narrow.
        """
        # the dispersion is the mean of its value on each table alone
        per_table = correctness.coverage_error(self.ranks.reshape(1, -1))
        per_table = per_table.reshape(self.ranks.shape)  # (t, p)
        return _judge(per_table, sources, rng, lower=-TOLERANCE)


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class JointMeasure:
    """The diversity or the fidelity of each real table's draws, over all axes at once."""

    per_table: np.ndarray  # (t,), from -1/2 to 1/2

    @property
    def mean(self) -> float:
        """The mean over the real tables, about 0 if their draws are as good as they are."""
        return float(self.per_table.mean())

    def judge(self, sources: np.ndarray, rng: np.random.Generator) -> Judgment:
        """The measure fails only below the tolerance."""
        return _judge(self.per_table[:, None], sources, rng, lower=-TOLERANCE)


def _judge(
    per_table: np.ndarray,  # (t, p), NaN where a table is not measured
    sources: np.ndarray,  # (t,)
    rng: np.random.Generator,
    lower: float = -np.inf,
    upper: float = np.inf,
) -> Judgment:
    """Judges the mean over the tables, per axis, by where its interval lies to the limits.
    An axis on which fewer than `FEWEST_TABLES` are measured stays undetermined.
    """
    names, source_of = np.unique(sources, return_inverse=True)
    measured = ~np.isnan(per_table)  # (t, p)
    totals = np.zeros((len(names), per_table.shape[1]))  # (sources, p)
    tables = np.zeros((len(names), per_table.shape[1]))  # (sources, p)
    np.add.at(totals, source_of, np.where(measured, per_table, 0.0))
    np.add.at(tables, source_of, measured)

    # tables of one source resemble each other, so whole sources are drawn with replacement
    even = np.full(len(names), 1 / len(names))
    times = rng.multinomial(len(names), even, size=RESAMPLINGS)  # (resamplings, sources)
    resampled_tables = times @ tables  # (resamplings, p)
    # a resampling without a table on an axis has no mean there
    resampled_tables[resampled_tables == 0] = np.nan
    means = (times @ totals) / resampled_tables  # (resamplings, p)

    estimate, low, high = np.full((3, per_table.shape[1]), np.nan)  # (p,) each
    for axis in np.flatnonzero(measured.any(axis=0)):
        estimate[axis] = np.nanmean(per_table[:, axis])
        low[axis], high[axis] = np.nanpercentile(means[:, axis], [2.5, 97.5])

    enough = measured.sum(axis=0) >= FEWEST_TABLES  # (p,)
    verdict = np.full(per_table.shape[1], 'undetermined')  # (p,)
    verdict[enough & (low >= lower) & (high <= upper)] = 'pass'
    verdict[enough & ((high < lower) | (low > upper))] = 'fail'
    return Judgment(estimate=estimate, low=low, high=high, verdict=verdict)


# =====================================================================================
# the tests
# =====================================================================================
# -------------------------------------------------------------------------------------
# the two-sample test
# -------------------------------------------------------------------------------------


def c2st(
    a: np.ndarray,
    b: np.ndarray,
    sources_a: np.ndarray,
    sources_b: np.ndarray,
    rng: np.random.Generator,
    permutations: int = 200,
) -> nulls.Comparison:
    """A random forest's AUC in telling two samples apart, against its null.

    The tables of one source resemble each other, so a source is never split:
    the forest is tested on sources it was not trained on,
    and in the null each source keeps or changes its side as a whole.
    A name in both `sources_a` and `sources_b` is one source.
    """
    ranks, labels = _rank_pooled(a, b)
    _, source_of = np.unique(np.concatenate([sources_a, sources_b]), return_inverse=True)
    fewest = _count_fewest_sources(labels, source_of)
    if fewest < FOLDS:
        raise ValueError(f'a sample has {fewest} sources, fewer than the {FOLDS} folds')

    statistic = _measure_auc(ranks, labels, source_of, rng)
    null = np.empty(permutations)
    for permutation in range(permutations):
        changed = _change_sides(labels, source_of, rng)
        null[permutation] = _measure_auc(ranks, changed, source_of, rng)
    return nulls.Comparison(statistic=statistic, null=null)


def _count_fewest_sources(labels: np.ndarray, source_of: np.ndarray) -> int:
    """How many sources the sample with fewer of them has."""
    return min(len(np.unique(source_of[labels == side])) for side in (0, 1))


def _change_sides(
    labels: np.ndarray, source_of: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """The labels after each source has kept or changed its side, with probability 1/2 each."""
    fewest = 0
    # with too few sources on a side, a fold may lack one sample and has no AUC
    while fewest < FOLDS:
        changes = rng.random(source_of.max() + 1) < 0.5  # (sources,)
        changed = np.where(changes[source_of], 1 - labels, labels)  # (s,)
        fewest = _count_fewest_sources(changed, source_of)
    return changed


def _measure_auc(
    ranks: np.ndarray, labels: np.ndarray, source_of: np.ndarray, rng: np.random.Generator
) -> np.float64:
    """The AUC of BayesVet's random forest, averaged over stratified folds of whole sources."""
    seed = int(rng.integers(2**32))
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    aucs = np.empty(FOLDS)
    for fold, (train, test) in enumerate(folds.split(ranks, labels, source_of)):
        forest = RandomForestClassifier(min_samples_leaf=5, random_state=seed)
        forest.fit(ranks[train], labels[train])
        probabilities = forest.predict_proba(ranks[test])[:, 1]  # (test,)
        aucs[fold] = roc_auc_score(labels[test], probabilities)
    return aucs.mean()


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


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The Wasserstein-1 distance per axis between two samples' ranks, i.e. the area between
    their empirical distribution functions on the pooled ranks.
    """
    ranks, labels = _rank_pooled(a, b)
    order = np.argsort(ranks, axis=0)  # (s, p)
    ordered_ranks = np.take_along_axis(ranks, order, axis=0)  # (s, p)
    ordered_labels = labels[order]  # (s, p)
    cdf_a = np.cumsum(ordered_labels == 0, axis=0) / np.sum(labels == 0)  # (s, p)
    cdf_b = np.cumsum(ordered_labels == 1, axis=0) / np.sum(labels == 1)  # (s, p)
    delta = np.abs(cdf_a - cdf_b)[:-1]  # (s − 1, p)
    gaps = np.diff(ordered_ranks, axis=0)  # (s − 1, p)
    return np.sum(delta * gaps, axis=0)  # (p,)


# -------------------------------------------------------------------------------------
# the containment
# -------------------------------------------------------------------------------------


def containment(
    sample: np.ndarray, reference: np.ndarray, band: tuple[float, float] = (1, 99)
) -> Containment:
    """The share of `sample`'s rows inside `reference`'s percentile `band` per axis.
    It compares two unpaired samples (paired draws are read by `rank_tables` and the joint measures).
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
# the ranks among paired draws
# -------------------------------------------------------------------------------------


def rank_tables(real: np.ndarray, draws: np.ndarray) -> Ranks:
    """Ranks each real table (t, p) among its own draws (t, s, p), per axis,
    if at least `FEWEST_DRAWS` of them show the axis.
    """
    ranks = _rank_paired(real, draws)  # (t, p)
    shown = np.sum(~np.isnan(draws), axis=1)  # (t, p)
    ranks[shown < FEWEST_DRAWS] = np.nan
    return Ranks(ranks=ranks)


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
# the fidelity of paired draws
# -------------------------------------------------------------------------------------


def measure_fidelity(
    real: np.ndarray, draws: np.ndarray, sources: np.ndarray, neighbors: int = NEIGHBORS
) -> JointMeasure:
    """The share of the draws (t, s, p) that lie at least as near to the real tables (t, p) as
    their own real table does, minus 1/2 (negative if the draws lie too far from them).
    A table's own source (t,) is left out of its neighbors.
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
    shares = _rank_paired(reaches[:, :1], reaches[:, 1:, None])[:, 0]  # (t,)
    return JointMeasure(per_table=shares - 0.5)


def _measure_reach(tables: np.ndarray, others: np.ndarray, neighbors: int) -> np.ndarray:
    """Each table's mean distance to its nearest `others`
    (a distance is the mean absolute difference over the axes, each ranked among the `others`).
    """
    apart = _measure_distances(tables, others, ruler=others)  # (tables, others)
    nearest = np.sort(apart, axis=1)[:, :neighbors]  # (tables, neighbors)
    return nearest.mean(axis=1)  # (tables,)


def _measure_distances(tables: np.ndarray, others: np.ndarray, ruler: np.ndarray) -> np.ndarray:
    """Each table's distance to each of the `others`
    (the mean absolute difference over the axes, each ranked among the `ruler`'s tables).
    """
    codes = _rank_among(tables, ruler)  # (tables, p)
    other_codes = _rank_among(others, ruler)  # (others, p)
    gaps = np.abs(codes[:, None] - other_codes[None])  # (tables, others, p)
    # an axis only one of two tables shows costs the largest gap between two ranks
    shown = ~np.isnan(tables)[:, None]  # (tables, 1, p)
    other_shown = ~np.isnan(others)[None]  # (1, others, p)
    gaps[shown != other_shown] = 1.0
    # an axis that neither table or no table of the ruler shows costs 0
    gaps[np.isnan(gaps)] = 0.0
    return gaps.mean(axis=2)  # (tables, others)


# -------------------------------------------------------------------------------------
# the diversity of paired draws
# -------------------------------------------------------------------------------------


def measure_diversity(
    real: np.ndarray, draws: np.ndarray, sources: np.ndarray, neighbors: int = NEIGHBORS
) -> JointMeasure:
    """1/2 minus the share of the draws (t, s, p) that lie at least as near to their nearest
    other draws as their own real table (t, p) does (negative if the draws are crowded).
    Each axis is ranked among the real tables of other sources (t,).
    Measure it only on the axes whose bias does not fail, since a shift lowers it too.
    """
    t, s, _ = draws.shape
    if s - 1 < neighbors:
        raise ValueError(f'a draw has {s - 1} other draws, fewer than the {neighbors} neighbors')

    reaches = np.empty((t, 1 + s))  # the real table's distance first, then its draws'
    for table in range(t):
        ruler = real[sources != sources[table]]
        pair = np.concatenate([real[[table]], draws[table]])  # (1 + s, p)
        apart = _measure_distances(pair, draws[table], ruler)  # (1 + s, s)
        # a draw is not its own neighbor
        apart[1 + np.arange(s), np.arange(s)] = np.inf
        reaches[table] = np.sort(apart, axis=1)[:, :neighbors].mean(axis=1)
    shares = _rank_paired(reaches[:, :1], reaches[:, 1:, None])[:, 0]  # (t,)
    return JointMeasure(per_table=0.5 - shares)


# -------------------------------------------------------------------------------------
# the four measures in their order
# -------------------------------------------------------------------------------------


def judge(
    real: np.ndarray, draws: np.ndarray, sources: np.ndarray, rng: np.random.Generator
) -> Judgments:
    """The verdicts on the paired draws (t, s, p) of the real tables (t, p) from their sources (t,)."""
    bias, dispersion = rank_tables(real, draws).judge(sources, rng)
    # a large shift also looks crowded
    unbiased = bias.verdict != 'fail'  # (p,)
    diversity = measure_diversity(real[:, unbiased], draws[:, :, unbiased], sources)
    fidelity = measure_fidelity(real, draws, sources)
    return Judgments(
        bias=bias,
        dispersion=dispersion,
        diversity=diversity.judge(sources, rng),
        fidelity=fidelity.judge(sources, rng),
    )
