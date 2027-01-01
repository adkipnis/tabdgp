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
Bias and dispersion read each axis separately, diversity and fidelity read all axes at once. Each
measure is 0 if the draws are as good as the real table itself.

Two samples: the four measures need draws that are paired with a real table. Some comparisons have
no such pairs (e.g. two sets of real tables, or the column types that our simulator draws by
default). There, we measure how well a classifier tells the two samples apart on all axes at once
(the classifier two-sample test, C2ST), how far they lie apart on each axis, and how much of one
sample lies within the range of the other.

contents:
---------
Judgment               the mean of a measure with its interval and its verdict
Measure                a measure on each real table, with its mean and its judgment
rank_tables            ranks each real table among its draws
measure_bias           measures whether the draws are too low or too high
measure_dispersion     measures whether the draws are too narrow or too wide
measure_pit_distance   measures how far the ranks are from uniform
judge_ranks            judges bias and dispersion
measure_diversity      measures whether the draws are crowded
measure_fidelity       measures whether the draws lie far from the real tables
Judgments              the verdicts on all four measures
judge                  judges the draws by all four measures
c2st                   tests whether a classifier tells two samples apart
distances              measures how far two samples lie apart on each axis
Containment            the share of a sample within the range of another
containment            measures this share, per axis and on all axes at once
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from bayesvet import agreement, correctness, nulls
from numpy.typing import NDArray
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

FEWEST_DRAWS = 20  # that have to show an axis, so that we rank their real table on it
FEWEST_TABLES = 30  # that have to be measured on an axis, so that it gets a verdict
TOLERANCE = 0.10  # the most that a measure may lie from 0
NEIGHBORS = 3  # the nearest tables that diversity and fidelity average over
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
    """The mean of a measure on each axis, with its 95% interval and its verdict."""

    estimate: np.ndarray  # (p,)
    interval: np.ndarray  # (p, 2), its lower and upper end
    # 'pass', 'fail' or 'undetermined', and 'unread' for dispersion where bias fails
    verdict: NDArray[np.str_]  # (p,)


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Measure:
    """One of the four measures, with a value per real table and axis."""

    per_table: np.ndarray  # (t, p), NaN where a table is not measured
    upper: float = np.inf  # the upper limit of the mean (the lower one is always -TOLERANCE)

    @property
    def table_count(self) -> np.ndarray:
        """Returns how many tables are measured on each axis."""
        return np.sum(~np.isnan(self.per_table), axis=0)  # (p,)

    @property
    def mean(self) -> np.ndarray:
        """Returns the mean over the real tables, per axis (NaN if no table is measured there)."""
        mean = np.full(self.per_table.shape[1], np.nan)  # (p,)
        for axis in np.flatnonzero(self.table_count):
            mean[axis] = np.nanmean(self.per_table[:, axis])
        return mean  # (p,)

    def judge(self, sources: np.ndarray, rng: np.random.Generator) -> Judgment:
        """Judges the mean over the real tables, per axis. It passes if its whole interval lies
        within the limits, and fails if its whole interval lies beyond one of them. Otherwise, it is
        undetermined (and always if too few tables are measured on the axis).
        """
        table_count = self.table_count  # (p,)
        means = _resample_means(self.per_table, sources, rng)  # (resamplings, p)
        interval = np.full((len(table_count), 2), np.nan)  # (p, 2)
        for axis in np.flatnonzero(table_count):
            interval[axis] = np.nanpercentile(means[:, axis], [2.5, 97.5])

        low, high = interval.T  # (p,) each
        enough = table_count >= FEWEST_TABLES  # (p,)
        verdict = np.full(len(table_count), 'undetermined')  # (p,)
        verdict[enough & (low >= -TOLERANCE) & (high <= self.upper)] = 'pass'
        verdict[enough & ((high < -TOLERANCE) | (low > self.upper))] = 'fail'
        return Judgment(estimate=self.mean, interval=interval, verdict=verdict)


def _resample_means(
    per_table: np.ndarray, sources: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Returns the mean over the tables in each bootstrap sample, per axis (NaN if none of its
    tables is measured there). We resample whole sources, because their tables resemble each other.
    """
    # sum over the tables of each source
    names, source_of = np.unique(sources, return_inverse=True)
    measured = ~np.isnan(per_table)  # (t, p)
    totals = np.zeros((len(names), per_table.shape[1]))  # (sources, p)
    counts = np.zeros((len(names), per_table.shape[1]))  # (sources, p)
    np.add.at(totals, source_of, np.where(measured, per_table, 0.0))
    np.add.at(counts, source_of, measured)

    # draw (with replacement) as many sources as there are
    even = np.full(len(names), 1 / len(names))
    times = rng.multinomial(len(names), even, size=RESAMPLINGS)  # (resamplings, sources)

    # average over the tables of the sources drawn
    resampled_counts = times @ counts  # (resamplings, p)
    resampled_counts[resampled_counts == 0] = np.nan
    return (times @ totals) / resampled_counts  # (resamplings, p)


# -------------------------------------------------------------------------------------
# one axis at a time: bias and dispersion
# -------------------------------------------------------------------------------------


def rank_tables(
    real: np.ndarray,  # (t, p)
    draws: np.ndarray,  # (t, s, p)
) -> np.ndarray:
    """Ranks each real table among its own draws, per axis: the share of the draws below it (a tie
    counts half). If the draws are as good as the real tables, these ranks are uniform (Talts et
    al., 2020).

    We leave out the draws that don't show the axis. NaN if the real table doesn't show it, or if
    fewer than FEWEST_DRAWS of its draws do.
    """
    value = real[:, None]  # (t, 1, p)
    below = np.sum(draws < value, axis=1)  # (t, p)
    tied = np.sum(draws == value, axis=1)  # (t, p)
    shown = np.sum(~np.isnan(draws), axis=1)  # (t, p)
    ranked = ~np.isnan(real) & (shown >= FEWEST_DRAWS)  # (t, p)
    ranks = np.full(real.shape, np.nan)
    ranks[ranked] = (below[ranked] + tied[ranked] / 2) / shown[ranked]
    return ranks  # (t, p)


def measure_bias(ranks: np.ndarray) -> Measure:
    """Returns whether the draws are too low or too high: 0.5 minus the rank of each real table. The
    mean is negative if the draws are too low, and positive if they are too high.
    """
    return Measure(per_table=0.5 - ranks, upper=TOLERANCE)


def measure_dispersion(ranks: np.ndarray) -> Measure:
    """Returns whether the draws are too narrow or too wide, by the coverage error of the ranks: how
    often the central x% interval of the draws contains the real table, minus x% (averaged over x
    from 50 to 99). The mean is negative if the draws are too narrow, and positive if they are too
    wide. It never fails for being too high, as they may be wider on purpose.
    """
    per_table = correctness.coverage_error(ranks.reshape(1, -1)).reshape(ranks.shape)
    return Measure(per_table=per_table)


def measure_pit_distance(ranks: np.ndarray) -> np.ndarray:
    """Returns how far the ranks are from uniform, per axis (the probability integral transform
    distance). It is 0 if they are uniform, and at most 0.5. Unlike bias and dispersion, it
    detects any difference, but doesn't tell its direction.
    """
    # BayesVet compares two samples, so an even grid stands in for the uniform distribution
    grid = (np.arange(1000) + 0.5) / 1000
    measured = np.full(ranks.shape[1], np.nan)  # (p,)
    for axis in range(ranks.shape[1]):
        ranked = ranks[~np.isnan(ranks[:, axis]), axis]
        if len(ranked) > 0:
            distance = agreement.pit_distance(grid[None, :, None], ranked[None, :, None])
            measured[axis] = distance.item()
    return measured  # (p,)


def judge_ranks(
    ranks: np.ndarray, sources: np.ndarray, rng: np.random.Generator
) -> tuple[Judgment, Judgment]:
    """Judges bias and dispersion. We don't read dispersion on an axis where bias fails, as a large
    shift also looks too narrow.
    """
    bias = measure_bias(ranks).judge(sources, rng)
    dispersion = measure_dispersion(ranks).judge(sources, rng)
    verdict = np.where(bias.verdict == 'fail', 'unread', dispersion.verdict)
    return bias, replace(dispersion, verdict=verdict)


# -------------------------------------------------------------------------------------
# all axes at once: diversity and fidelity
# -------------------------------------------------------------------------------------


def measure_diversity(
    real: np.ndarray,  # (t, p)
    draws: np.ndarray,  # (t, s, p)
    sources: np.ndarray,  # (t,)
    neighbors: int = NEIGHBORS,
) -> Measure:
    """Returns whether the draws of each real table are crowded. It is about 0 if they are as spread
    out as the real table, and negative if they lie closer to each other than the real table does to
    them.

    Diversity is 0.5 minus the share of the draws that lie at least as close to their nearest other
    draws as the real table does (a tie counts half). Note that a shift lowers it too, so only
    measure it on the axes where bias doesn't fail.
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
        own = draws[table]  # (s, p)
        from_real = _average_rank_differences(real[[table]], own, reference=others)  # (1, s)
        from_draws = _average_rank_differences(own, own, reference=others)  # (s, s)
        # a draw is not its own neighbor
        np.fill_diagonal(from_draws, np.inf)
        shares[table] = _measure_closer_share(from_real, from_draws, neighbors)
    return Measure(per_table=0.5 - shares[:, None])


def measure_fidelity(
    real: np.ndarray,  # (t, p)
    draws: np.ndarray,  # (t, s, p)
    sources: np.ndarray,  # (t,)
    neighbors: int = NEIGHBORS,
) -> Measure:
    """Returns whether the draws of each real table resemble the real tables. It is about 0 if they
    lie as close to them as their own real table does, and negative if they lie farther away.

    Fidelity is the share of the draws that lie at least as close to their nearest real tables as
    their own real table does (a tie counts half), minus 0.5 (cf. Naeem et al., 2020).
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
    # one real table at a time, as all differences at once would not fit in memory
    for table in range(t):
        # we leave out real tables of the same source, as they resemble each other
        others = real[sources != sources[table]]  # (others, p)
        from_real = _average_rank_differences(real[[table]], others, reference=others)
        from_draws = _average_rank_differences(draws[table], others, reference=others)
        shares[table] = _measure_closer_share(from_real, from_draws, neighbors)
    return Measure(per_table=shares[:, None] - 0.5)


def _average_rank_differences(
    tables: np.ndarray, others: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Returns how far each of the `tables` lies from each of the `others`: their absolute
    difference in rank on each axis (among the `reference` tables), averaged over all axes. If only
    one of two tables shows an axis, we count a difference of 1 (and of 0 if neither does).
    """
    ranks = _rank_among(tables, reference)  # (tables, p)
    other_ranks = _rank_among(others, reference)  # (others, p)
    differences = np.abs(ranks[:, None] - other_ranks[None])  # (tables, others, p)
    shown = ~np.isnan(tables)[:, None]  # (tables, 1, p)
    other_shown = ~np.isnan(others)[None]  # (1, others, p)
    # an axis that no reference table shows has no ranks, so two tables that show it differ by 0
    differences = np.where(np.isnan(differences), shown != other_shown, differences)
    return differences.mean(axis=2)  # (tables, others)


def _measure_closer_share(
    from_real: np.ndarray,  # (1, candidates)
    from_draws: np.ndarray,  # (s, candidates)
    neighbors: int,
) -> float:
    """Returns the share of the draws that lie closer to their nearest neighbors than their real
    table does (a tie counts half). A row holds how far one table lies from each candidate for a
    neighbor.
    """
    nearest_to_real = np.sort(from_real, axis=1)[:, :neighbors]  # (1, neighbors)
    nearest_to_draws = np.sort(from_draws, axis=1)[:, :neighbors]  # (s, neighbors)
    real_mean = nearest_to_real.mean(axis=1, keepdims=True)  # (1, 1)
    draw_means = nearest_to_draws.mean(axis=1, keepdims=True)  # (s, 1)
    return _rank_among(real_mean, draw_means).item()


# -------------------------------------------------------------------------------------
# all four measures
# -------------------------------------------------------------------------------------


@pydantic_dataclass(frozen=True)
class Judgments:
    """The verdicts on the four measures, in the order in which we read them."""

    bias: Judgment
    dispersion: Judgment
    diversity: Judgment  # on the axes where bias doesn't fail
    fidelity: Judgment


def judge(
    real: np.ndarray,  # (t, p)
    draws: np.ndarray,  # (t, s, p)
    sources: np.ndarray,  # (t,)
    rng: np.random.Generator,
) -> Judgments:
    """Judges the draws of the real tables by all four measures. We leave the axes where bias fails
    out of dispersion and diversity, as a large shift also looks too narrow and crowded.
    """
    bias, dispersion = judge_ranks(rank_tables(real, draws), sources, rng)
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
