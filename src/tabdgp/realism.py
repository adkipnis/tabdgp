"""realism.py defines how we quantify the realism of our simulator, given a reference set of real
tables.

We summarize each table by a vector of summary statistics (see `summary.py`) and call each statistic
an axis. An axis that is undefined on a specific table is NaN. We compare these vectors in two ways.

Paired draws: for each real table, we draw several tables at its schema (i.e. with the same size,
column types and levels) and compare the real table with its own draws. Four measures tell us
whether the draws are off:
- bias: the draws are too low or too high on an axis.
- dispersion: the draws are too narrow or too wide on an axis.
- diversity: the draws are crowded, i.e. closer to each other than the real table is to them.
- fidelity: the draws lie farther from the real tables than their own real table does.
The bias and the dispersion read each axis separately, the diversity and the fidelity read all axes
at once. Each measure is 0 if the draws are as good as the real table itself.

Two samples: the four measures need draws that are paired with a real table. Some comparisons have
no such pairs (e.g. two sets of real tables, or the column types that our simulator draws by
default). There, we measure how well a classifier tells the two samples apart on all axes at once
(the classifier two-sample test, C2ST), how far they lie apart on each axis, and how much of one
sample lies within the range of the other.

contents:
---------
Judgment            a measure with its interval and its verdict
Ranks               the ranks of the real tables among their draws, with the bias and the dispersion
rank_tables         ranks each real table among its draws
JointMeasure        the diversity or the fidelity of each real table's draws
measure_diversity   measures whether the draws are crowded
measure_fidelity    measures whether the draws lie far from the real tables
Judgments           the verdicts on all four measures
judge               judges the draws by all four measures
c2st                tests whether a classifier tells two samples apart
distances           measures how far two samples lie apart on each axis
Containment         the share of a sample within the range of another
containment         measures this share, per axis and on all axes at once
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from bayesvet import agreement, correctness, nulls
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

FEWEST_DRAWS = 20  # that have to show an axis, so that we rank their real table on it
FEWEST_TABLES = 30  # that have to be measured on an axis, so that it gets a verdict
TOLERANCE = 0.10  # the most that a measure may lie from 0
NEIGHBORS = 3  # the nearest tables that the diversity and the fidelity average over
RESAMPLINGS = 4000  # of the sources, for the interval of a measure
FOLDS = 5  # of the c2st

# =====================================================================================
# paired draws
# =====================================================================================
# -------------------------------------------------------------------------------------
# the verdict on a measure
# -------------------------------------------------------------------------------------


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Judgment:
    """A measure on each axis, with its 95% interval and its verdict. The diversity and the fidelity
    read all axes at once, so they only have one entry.
    """

    estimate: np.ndarray  # (p,)
    low: np.ndarray  # (p,)
    high: np.ndarray  # (p,)
    # 'pass', 'fail' or 'undetermined', and 'unread' for the dispersion where the bias fails
    verdict: np.ndarray  # (p,)


def _judge(
    per_table: np.ndarray,  # (t, p), NaN where a table is not measured
    sources: np.ndarray,  # (t,)
    rng: np.random.Generator,
    lower: float = -np.inf,
    upper: float = np.inf,
) -> Judgment:
    """Judges the mean of a measure over the real tables, per axis. It passes if its whole interval
    lies within the limits, and fails if its whole interval lies beyond one of them. Otherwise, it
    is undetermined (and always if too few tables are measured on the axis).
    """
    axes = per_table.shape[1]
    tables = np.sum(~np.isnan(per_table), axis=0)  # (p,)
    means = _resample_means(per_table, sources, rng)  # (resamplings, p)
    estimate, low, high = np.full((3, axes), np.nan)  # (p,) each
    for axis in np.flatnonzero(tables):
        estimate[axis] = np.nanmean(per_table[:, axis])
        low[axis], high[axis] = np.nanpercentile(means[:, axis], [2.5, 97.5])

    enough = tables >= FEWEST_TABLES  # (p,)
    verdict = np.full(axes, 'undetermined')  # (p,)
    verdict[enough & (low >= lower) & (high <= upper)] = 'pass'
    verdict[enough & ((high < lower) | (low > upper))] = 'fail'
    return Judgment(estimate=estimate, low=low, high=high, verdict=verdict)


def _resample_means(
    per_table: np.ndarray, sources: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Returns the mean over the tables in each bootstrap sample, per axis (NaN if none of its
    tables is measured there). We resample whole sources, as their tables resemble each other.
    """
    # first, sum over the tables of each source
    names, source_of = np.unique(sources, return_inverse=True)
    measured = ~np.isnan(per_table)  # (t, p)
    totals = np.zeros((len(names), per_table.shape[1]))  # (sources, p)
    tables = np.zeros((len(names), per_table.shape[1]))  # (sources, p)
    np.add.at(totals, source_of, np.where(measured, per_table, 0.0))
    np.add.at(tables, source_of, measured)

    # then, draw as many sources as there are, with replacement
    even = np.full(len(names), 1 / len(names))
    times = rng.multinomial(len(names), even, size=RESAMPLINGS)  # (resamplings, sources)

    # finally, average over the tables of the sources drawn
    resampled_tables = times @ tables  # (resamplings, p)
    resampled_tables[resampled_tables == 0] = np.nan
    return (times @ totals) / resampled_tables  # (resamplings, p)


# -------------------------------------------------------------------------------------
# one axis at a time: the bias and the dispersion
# -------------------------------------------------------------------------------------


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Ranks:
    """The rank of each real table among its own draws, per axis. It is 0 if the real table lies
    below all of them, and 1 if it lies above all of them. If the draws are as good as the real
    tables, these ranks are uniform (Talts et al., 2020).
    """

    ranks: np.ndarray  # (t, p), NaN where a table is not ranked on an axis

    @property
    def tables(self) -> np.ndarray:
        """Returns how many tables are ranked on each axis."""
        return np.sum(~np.isnan(self.ranks), axis=0)  # (p,)

    @property
    def bias(self) -> np.ndarray:
        """Returns 0.5 minus the mean rank of the real tables, per axis. It is negative if the draws
        are too low, and positive if they are too high.
        """
        # NaN where no table is ranked
        with np.errstate(invalid='ignore'):
            mean_rank = np.nansum(self.ranks, axis=0) / self.tables  # (p,)
        return 0.5 - mean_rank  # (p,)

    @property
    def dispersion(self) -> np.ndarray:
        """Returns the coverage error of the ranks, per axis: how often the central x% interval of
        the draws contains the real table, minus x% (averaged over x from 50 to 99). It is negative
        if the draws are too narrow, and positive if they are too wide.
        """
        return correctness.coverage_error(self.ranks)  # (p,)

    @property
    def pit_distance(self) -> np.ndarray:
        """Returns how far the ranks are from uniform, per axis (the probability integral transform
        distance). It is 0 if they are uniform, and at most 0.5. Unlike the bias and the dispersion,
        it detects any difference, but doesn't tell its direction.
        """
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
        """Judges the bias and the dispersion. We don't read the dispersion of an axis that fails
        the bias, as a large shift also looks too narrow.
        """
        bias = self.judge_bias(sources, rng)
        dispersion = self.judge_dispersion(sources, rng)
        verdict = np.where(bias.verdict == 'fail', 'unread', dispersion.verdict)
        return bias, replace(dispersion, verdict=verdict)

    def judge_bias(self, sources: np.ndarray, rng: np.random.Generator) -> Judgment:
        """Judges the bias, which fails if the draws are too low or too high."""
        return _judge(0.5 - self.ranks, sources, rng, lower=-TOLERANCE, upper=TOLERANCE)

    def judge_dispersion(self, sources: np.ndarray, rng: np.random.Generator) -> Judgment:
        """Judges the dispersion, which only fails if the draws are too narrow (they may be wider
        than the real tables on purpose). Note that it also judges the axes that fail the bias.
        """
        # the dispersion is the mean of its value on each table alone
        per_table = correctness.coverage_error(self.ranks.reshape(1, -1))
        per_table = per_table.reshape(self.ranks.shape)  # (t, p)
        return _judge(per_table, sources, rng, lower=-TOLERANCE)


def rank_tables(
    real: np.ndarray,  # (t, p)
    draws: np.ndarray,  # (t, s, p)
) -> Ranks:
    """Ranks each real table among its own draws, per axis: the share of the draws below it (a tie
    counts half). We leave out the draws that don't show the axis. NaN if the real table doesn't
    show it, or if fewer than FEWEST_DRAWS of its draws do.
    """
    value = real[:, None]  # (t, 1, p)
    below = np.sum(draws < value, axis=1)  # (t, p)
    tied = np.sum(draws == value, axis=1)  # (t, p)
    shown = np.sum(~np.isnan(draws), axis=1)  # (t, p)
    ranked = ~np.isnan(real) & (shown >= FEWEST_DRAWS)  # (t, p)
    ranks = np.full(real.shape, np.nan)
    ranks[ranked] = (below[ranked] + tied[ranked] / 2) / shown[ranked]
    return Ranks(ranks=ranks)


# -------------------------------------------------------------------------------------
# all axes at once: the diversity and the fidelity
# -------------------------------------------------------------------------------------


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class JointMeasure:
    """The diversity or the fidelity of each real table's draws."""

    per_table: np.ndarray  # (t,), from -0.5 to 0.5

    @property
    def mean(self) -> float:
        """Returns the mean over the real tables."""
        return float(self.per_table.mean())

    def judge(self, sources: np.ndarray, rng: np.random.Generator) -> Judgment:
        """Judges the measure, which only fails if it is too low."""
        return _judge(self.per_table[:, None], sources, rng, lower=-TOLERANCE)


def measure_diversity(
    real: np.ndarray,  # (t, p)
    draws: np.ndarray,  # (t, s, p)
    sources: np.ndarray,  # (t,)
    neighbors: int = NEIGHBORS,
) -> JointMeasure:
    """Returns whether the draws of each real table are crowded. It is about 0 if they are as spread
    out as the real table, and negative if they lie closer to each other than the real table does to
    them.

    The diversity is 0.5 minus the share of the draws that lie at least as close to their nearest
    other draws as the real table does (a tie counts half). Note that a shift lowers it too, so only
    measure it on the axes that don't fail the bias.
    """
    t, s, _ = draws.shape
    if s - 1 < neighbors:
        raise ValueError(f'a draw has {s - 1} other draws, fewer than the {neighbors} neighbors')
    if len(np.unique(sources)) < 2:
        raise ValueError(
            'the real tables share one source, so none is left to rank the draws among'
        )

    shares = np.empty(t)
    for table in range(t):
        # we leave out real tables of the same source, as they resemble each other
        others = real[sources != sources[table]]  # (others, p)
        together = np.concatenate([real[[table]], draws[table]])  # (1 + s, p)
        apart = _measure_table_distances(together, draws[table], reference=others)  # (1 + s, s)
        # a draw is not its own neighbor
        apart[1 + np.arange(s), np.arange(s)] = np.inf
        shares[table] = _rank_real_table(apart, neighbors)
    return JointMeasure(per_table=0.5 - shares)


def measure_fidelity(
    real: np.ndarray,  # (t, p)
    draws: np.ndarray,  # (t, s, p)
    sources: np.ndarray,  # (t,)
    neighbors: int = NEIGHBORS,
) -> JointMeasure:
    """Returns whether the draws of each real table resemble the real tables. It is about 0 if they
    lie as close to them as their own real table does, and negative if they lie farther away.

    The fidelity is the share of the draws that lie at least as close to their nearest real tables
    as their own real table does (a tie counts half), minus 0.5 (cf. Naeem et al., 2020).
    """
    t = len(real)
    # the tables of the largest source have the fewest neighbors
    _, source_sizes = np.unique(sources, return_counts=True)
    fewest_others = t - int(source_sizes.max())
    if fewest_others < neighbors:
        raise ValueError(
            f'a source leaves {fewest_others} real tables of other sources, '
            f'fewer than the {neighbors} neighbors'
        )

    shares = np.empty(t)
    # one real table at a time, as all distances at once would not fit in memory
    for table in range(t):
        # we leave out real tables of the same source, as they resemble each other
        others = real[sources != sources[table]]  # (others, p)
        together = np.concatenate([real[[table]], draws[table]])  # (1 + s, p)
        apart = _measure_table_distances(together, others, reference=others)  # (1 + s, others)
        shares[table] = _rank_real_table(apart, neighbors)
    return JointMeasure(per_table=shares - 0.5)


def _measure_table_distances(
    tables: np.ndarray, others: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Returns the distance of each of the `tables` to each of the `others`. We rank both on each
    axis (among the `reference` tables) and average their absolute rank differences over all axes.
    If only one of two tables shows an axis, we count a difference of 1 (and of 0 if neither does).
    """
    ranks = _rank_among(tables, reference)  # (tables, p)
    other_ranks = _rank_among(others, reference)  # (others, p)
    differences = np.abs(ranks[:, None] - other_ranks[None])  # (tables, others, p)
    shown = ~np.isnan(tables)[:, None]  # (tables, 1, p)
    other_shown = ~np.isnan(others)[None]  # (1, others, p)
    # an axis that no reference table shows has no ranks, so two tables that show it differ by 0
    differences = np.where(np.isnan(differences), shown != other_shown, differences)
    return differences.mean(axis=2)  # (tables, others)


def _rank_real_table(apart: np.ndarray, neighbors: int) -> float:
    """Ranks a real table (the first row) among its draws (the other rows) by the mean distance to
    their nearest neighbors (the columns).
    """
    to_nearest = np.sort(apart, axis=1)[:, :neighbors].mean(axis=1)  # (1 + s,)
    return _rank_among(to_nearest[:1, None], to_nearest[1:, None]).item()


# -------------------------------------------------------------------------------------
# all four measures
# -------------------------------------------------------------------------------------


@pydantic_dataclass(frozen=True)
class Judgments:
    """The verdicts on the four measures, in the order in which we read them."""

    bias: Judgment
    dispersion: Judgment
    diversity: Judgment  # on the axes that don't fail the bias
    fidelity: Judgment


def judge(
    real: np.ndarray,  # (t, p)
    draws: np.ndarray,  # (t, s, p)
    sources: np.ndarray,  # (t,)
    rng: np.random.Generator,
) -> Judgments:
    """Judges the draws of the real tables by all four measures. An axis that fails the bias is left
    out of the dispersion and the diversity, as a large shift also looks too narrow and crowded.
    """
    bias, dispersion = rank_tables(real, draws).judge(sources, rng)
    unbiased = bias.verdict != 'fail'  # (p,)
    diversity = measure_diversity(real[:, unbiased], draws[:, :, unbiased], sources)
    fidelity = measure_fidelity(real, draws, sources)
    return Judgments(
        bias=bias,
        dispersion=dispersion,
        diversity=diversity.judge(sources, rng),
        fidelity=fidelity.judge(sources, rng),
    )


# =====================================================================================
# two samples
# =====================================================================================
# -------------------------------------------------------------------------------------
# the classifier two-sample test
# -------------------------------------------------------------------------------------


def c2st(
    a: np.ndarray,
    b: np.ndarray,
    sources_a: np.ndarray,
    sources_b: np.ndarray,
    rng: np.random.Generator,
    permutations: int = 200,
) -> nulls.Comparison:
    """Returns how well a random forest tells two samples apart, next to its null distribution. We
    measure this by the area under the ROC curve (AUC). It is about 0.5 if the samples come from the
    same distribution, and 1 if the forest tells them apart perfectly.

    We never split a source, as the forest could otherwise recognize a table by its source. Thus, we
    test the forest on sources that it was not trained on, and each source keeps or changes its
    sample as a whole in the null. A name in both `sources_a` and `sources_b` is one source.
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
    """Counts the sources of the sample that has fewer of them."""
    return min(len(np.unique(source_of[labels == side])) for side in (0, 1))


def _change_sides(
    labels: np.ndarray, source_of: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Returns the labels after each source kept or changed its sample (with probability 1/2)."""
    fewest = 0
    # with too few sources in a sample, a fold may lack this sample and has no AUC
    while fewest < FOLDS:
        changes = rng.random(source_of.max() + 1) < 0.5  # (sources,)
        changed = np.where(changes[source_of], 1 - labels, labels)  # (s,)
        fewest = _count_fewest_sources(changed, source_of)
    return changed


def _measure_auc(
    ranks: np.ndarray, labels: np.ndarray, source_of: np.ndarray, rng: np.random.Generator
) -> np.float64:
    """Returns the AUC of BayesVet's random forest, averaged over stratified folds that keep each
    source whole.
    """
    seed = int(rng.integers(2**32))
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    aucs = np.empty(FOLDS)
    for fold, (train, test) in enumerate(folds.split(ranks, labels, source_of)):
        forest = RandomForestClassifier(min_samples_leaf=5, random_state=seed)
        forest.fit(ranks[train], labels[train])
        probabilities = forest.predict_proba(ranks[test])[:, 1]  # (test,)
        aucs[fold] = roc_auc_score(labels[test], probabilities)
    return aucs.mean()


# -------------------------------------------------------------------------------------
# the distance per axis
# -------------------------------------------------------------------------------------


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Returns how far two samples lie apart on each axis (the Wasserstein-1 distance of their
    pooled ranks). It is 0 if they are distributed alike, and 0.5 if all values of one sample lie
    below all values of the other. It can exceed 0.5 if one sample shows the axis more often, as we
    rank a missing value at -1.

    distance = ∫ |F_a(x) - F_b(x)| dx, with F_a and F_b the distribution functions of the ranks.
    """
    ranks, labels = _rank_pooled(a, b)
    order = np.argsort(ranks, axis=0)  # (s, p)
    ordered_ranks = np.take_along_axis(ranks, order, axis=0)  # (s, p)
    ordered_labels = labels[order]  # (s, p)
    cdf_a = np.cumsum(ordered_labels == 0, axis=0) / np.sum(labels == 0)  # (s, p)
    cdf_b = np.cumsum(ordered_labels == 1, axis=0) / np.sum(labels == 1)  # (s, p)
    delta = np.abs(cdf_a - cdf_b)[:-1]  # (s - 1, p)
    gaps = np.diff(ordered_ranks, axis=0)  # (s - 1, p)
    return np.sum(delta * gaps, axis=0)  # (p,)


# -------------------------------------------------------------------------------------
# the containment
# -------------------------------------------------------------------------------------


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Containment:
    """The share of a sample's tables within the range of a reference."""

    per_axis: np.ndarray  # (p,)
    every_axis: float  # the share of the tables that lie within it on all axes


def containment(
    sample: np.ndarray, reference: np.ndarray, band: tuple[float, float] = (1, 99)
) -> Containment:
    """Returns how much of a sample lies within the range of a reference, i.e. between two
    percentiles of the reference on each axis (the `band`). A missing value lies below all others.
    """
    ranks, labels = _rank_pooled(sample, reference)
    sample_ranks = ranks[labels == 0]  # (s, p)
    reference_ranks = ranks[labels == 1]  # (s, p)
    # the range ends at observed values ('nearest'), so ranks and raw values agree on who is inside
    low, high = np.percentile(reference_ranks, band, axis=0, method='nearest')  # (p,)
    inside = (low <= sample_ranks) & (sample_ranks <= high)  # (s, p)
    per_axis = inside.mean(axis=0)  # (p,)
    every_axis = float(inside.all(axis=1).mean())
    return Containment(per_axis=per_axis, every_axis=every_axis)


# =====================================================================================
# the ranks per axis
# =====================================================================================


def _rank_pooled(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ranks the tables of both samples together, per axis. A missing value gets the rank -1, so
    that it lies below all others. Also returns the sample of each table (0 for `a`, 1 for `b`).
    """
    pooled = np.concatenate([a, b])  # (s, p)
    labels = np.repeat([0, 1], [len(a), len(b)])  # (s,)
    ranks = _rank_among(pooled, pooled)  # (s, p)
    ranks[np.isnan(ranks)] = -1.0
    return ranks, labels


def _rank_among(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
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
