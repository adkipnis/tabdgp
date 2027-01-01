"""summary.py defines how we summarize a table by a vector of statistics.

To compare simulated tables with real ones, we measure the same statistics on each of them
(e.g. the median skewness of the continuous columns). We call these statistics the summary axes
of a table. If a table cannot show an axis (e.g. because it has no continuous column), the axis
is NaN.

The summary axes describe four parts of a table:
- single column: the shape of each covariate (e.g. how skewed it is, or how often its most common
  value occurs). We aggregate it over all covariates of the same type.
- between covariates: how strongly the covariates are related, whether a rank correlation misses
  some of their dependence, how close they are to collinear (condition index), and whether a few
  rows lie far from all others (leverage).
- outcome alone: the shape of y.
- between covariates and outcome: the largest relation of y with a covariate.

How we measure the relation of two columns depends on their types. A ranked column is continuous,
count, binary or ordered:
- two ranked columns: the absolute value of Spearman's ρ
- a ranked and a categorical column: the correlation ratio η of the ranks over the levels
- two categorical columns: Cramér's V
Each of them lies between 0 and 1. Note that η and V grow by chance with the number of levels, so
we correct them for it on the axes that cover all types.

contents:
---------
AXES      the names of the axes, in the order of the vector
measure   summarizes a table on every axis
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import NormalDist

import numpy as np

from tabdgp.column import Column, ColumnType
from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome

SHUFFLE_SEED = 0

# =====================================================================================
# the axes
# =====================================================================================
# the summary vector is a plain array, so these names say which of its entries holds which axis
# (e.g. to read a single axis, or to label the axes in a report).
# the name of a covariate statistic consists of the type, the statistic and the aggregate.
# note that we calculate more statistics and aggregates than these, and only keep the ones listed.

AXES: tuple[str, ...] = (
    # a single column
    'continuous_skewness_median',
    'continuous_skewness_max',
    'continuous_excess_kurtosis_median',
    'continuous_excess_kurtosis_max',
    'continuous_kelly_skewness_median',
    'continuous_bimodality_median',
    'continuous_distinct_share_median',
    'continuous_distinct_share_min',
    'continuous_mode_share_median',
    'continuous_mode_share_max',
    'count_skewness_max',
    'count_excess_kurtosis_max',
    'count_dispersion_max',
    'count_distinct_share_median',
    'count_mode_share_median',
    'count_zero_excess_median',
    'binary_largest_level_share_max',
    'categorical_largest_level_share_median',
    'categorical_smallest_level_share_min',
    'ordered_largest_level_share_median',
    'ordered_largest_level_share_max',
    'ordered_smallest_level_share_median',
    'ordered_smallest_level_share_min',
    'ordered_skewness_median',
    'level_balance_median',
    # between covariates
    'count_relation_max',
    'binary_relation_max',
    'categorical_relation_max',
    'ordered_relation_max',
    'corrected_pair_relation_median',
    'corrected_relation_median',
    'corrected_relation_p90',
    'not_monotone_p90',
    'condition_index',
    'leverage',
    # the outcome alone
    'y_continuous_skewness',
    'y_continuous_distinct_share',
    'y_continuous_mode_share',
    'y_count_excess_kurtosis',
    'y_count_dispersion',
    'y_count_distinct_share',
    'y_count_mode_share',
    'y_level_balance',
    # between covariates and outcome
    'y_relation',
)

# =====================================================================================
# the measure
# =====================================================================================


def measure(covariates: Covariates, outcome: Outcome | None) -> np.ndarray:
    """Returns the summary vector of a table, in the order of AXES.
    NaN on each axis that the table cannot show.
    """
    columns, metadata = _select_covariates(covariates)
    measured = {
        **_measure_shapes(columns, metadata),
        **_measure_relations(columns, metadata, outcome),
        'condition_index': _measure_condition_index(covariates),
        'leverage': _measure_leverage(_select_numeric(columns, metadata)),
    }
    if outcome is not None:
        measured.update(_measure_outcome(outcome.columns['y'], outcome.metadata['y']))

    # finally, pick the axes in order (an axis that we did not measure is NaN)
    return np.array([measured.get(axis, math.nan) for axis in AXES])  # (p,)


def _select_covariates(
    covariates: Covariates,
) -> tuple[dict[str, np.ndarray], dict[str, Column]]:
    """Returns the columns that we summarize and their metadata, i.e. without grouping factors."""
    columns: dict[str, np.ndarray] = {}
    metadata: dict[str, Column] = {}
    for name, column in covariates.metadata.items():
        if column.role == 'covariate':
            columns[name] = covariates.columns[name]
            metadata[name] = column
    return columns, metadata


def _select_numeric(
    columns: dict[str, np.ndarray], metadata: dict[str, Column]
) -> list[np.ndarray]:
    """Returns the numeric covariates (continuous or count), as some axes are specific to them."""
    numeric: list[np.ndarray] = []
    for name, column in metadata.items():
        if column.levels is None:
            numeric.append(columns[name].astype(np.float64))
    return numeric


# -------------------------------------------------------------------------------------
# a single column
# -------------------------------------------------------------------------------------


def _measure_shapes(
    columns: dict[str, np.ndarray], metadata: dict[str, Column]
) -> dict[str, float]:
    """Returns the axes of the single columns, i.e. each statistic aggregated over the covariates
    of one type.
    """
    # first, collect the values of each statistic
    values: dict[str, list[float]] = defaultdict(list)
    for name, column in metadata.items():
        for statistic, value in _measure_column(columns[name], column).items():
            # otherwise, columns skewed to the left and to the right would cancel out
            if statistic == 'skewness':
                value = abs(value)
            values[f'{column.type}_{statistic}'].append(value)
    # we leave out binary columns: their balance would only restate their largest level share
    values['level_balance'] = values['categorical_level_balance'] + values['ordered_level_balance']

    # then, aggregate them
    shapes: dict[str, float] = {}
    for statistic, measured in values.items():
        for aggregate, value in _aggregate_across_covariates(measured).items():
            shapes[f'{statistic}_{aggregate}'] = value
    return shapes


def _measure_column(values: np.ndarray, column: Column) -> dict[str, float]:
    if column.levels is None:
        return _measure_marginal(values, column.type)
    return _measure_levels(values, column)


def _measure_marginal(values: np.ndarray, type: ColumnType) -> dict[str, float]:
    """Returns the statistics of a continuous or count column: how asymmetric it is, how heavy its
    tails are, whether it has two peaks, and how many of its values are tied. For a count, we also
    measure whether it varies more than a Poisson and is zero-inflated.
    """
    values = values.astype(np.float64)  # (n,)
    rows = len(values)
    mean = float(values.mean())
    variance, skewness, excess_kurtosis = _measure_moments(values)
    _, counts = np.unique(values, return_counts=True)  # (u,)
    statistics = {
        'skewness': skewness,
        'excess_kurtosis': excess_kurtosis,
        'kelly_skewness': _measure_kelly_skewness(values),
        'bimodality': _measure_bimodality(rows, skewness, excess_kurtosis),
        'distinct_share': len(counts) / rows,
        'mode_share': int(counts.max()) / rows,
    }
    if type == 'count':
        zero_share = float(np.mean(values == 0))
        # 1 for a Poisson, above 1 for an overdispersed count
        statistics['dispersion'] = variance / mean
        statistics['zero_excess'] = zero_share - _expect_zero_share(mean, variance)
    return statistics


def _measure_moments(values: np.ndarray) -> tuple[float, float, float]:
    """Returns the variance, the skewness and the excess kurtosis (without a bias correction)."""
    deviations = values - values.mean()  # (n,)
    m2 = np.mean(deviations**2)
    m3 = np.mean(deviations**3)
    m4 = np.mean(deviations**4)
    return float(m2), float(m3 / m2**1.5), float(m4 / m2**2 - 3)


def _measure_kelly_skewness(values: np.ndarray) -> float:
    """Returns Kelly's skewness by its absolute value, i.e. how far the median lies from the middle
    between P10 and P90. It is 0 if the median lies in the middle and 1 if it equals P10 or P90.
    Unlike the skewness, it barely depends on a few outliers.
    """
    q10, q50, q90 = np.quantile(values, [0.1, 0.5, 0.9])
    # if most rows share one value, there is no spread to divide by
    if q90 == q10:
        return math.nan
    return float(abs(q90 + q10 - 2 * q50) / (q90 - q10))


def _measure_bimodality(n: int, skewness: float, excess_kurtosis: float) -> float:
    """Returns Sarle's bimodality coefficient (Pfister et al., 2013). With many rows, it is about
    1/3 for a normal column, 5/9 for a uniform one and 1 for a column with only two values.
    NaN below four rows (the bias correction divides by n - 3).
    """
    if n < 4:
        return math.nan
    # first, correct the skewness and the excess kurtosis for their bias
    g1 = skewness * math.sqrt(n * (n - 1)) / (n - 2)
    g2 = ((n + 1) * excess_kurtosis + 6) * (n - 1) / ((n - 2) * (n - 3))
    return (g1**2 + 1) / (g2 + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def _expect_zero_share(mean: float, variance: float) -> float:
    """Returns the share of zeros that we expect from a count with this mean and variance, if it
    follows a negative binomial.
    """
    # a negative binomial cannot vary less than a Poisson, so we use a Poisson there
    if variance <= mean:
        return math.exp(-mean)
    # P(0) = (m/v)^r, with m the mean, v the variance and r = m²/(v - m) the size
    return (mean / variance) ** (mean**2 / (variance - mean))


def _measure_levels(codes: np.ndarray, column: Column) -> dict[str, float]:
    """Returns the largest and smallest level share of a coded column, and how balanced its levels
    are. The balance is 1 if all levels are equally frequent, and near 0 if one level holds nearly
    all rows. For an ordered column, we also measure the skewness of its codes.
    """
    shares = np.bincount(codes, minlength=column.levels) / len(codes)  # (k,)
    present = shares[shares > 0]
    # the balance is the entropy of the shares, relative to that of k equally frequent levels
    entropy = -np.sum(present * np.log(present))
    statistics = {
        'largest_level_share': float(shares.max()),
        'smallest_level_share': float(shares.min()),
        'level_balance': float(entropy / math.log(column.levels)),
    }
    if column.type == 'ordered':
        _, skewness, _ = _measure_moments(codes.astype(np.float64))
        statistics['skewness'] = skewness
    return statistics


def _aggregate_across_covariates(values: list[float]) -> dict[str, float]:
    """Returns the minimum, median and maximum of a statistic across the covariates that have it.
    The maximum ignores the sign, so that light tails count as much as heavy ones.
    """
    present = [value for value in values if not math.isnan(value)]
    if not present:
        return {}
    return {
        'min': float(np.min(present)),
        'median': float(np.median(present)),
        'max': float(np.max(np.abs(present))),
    }


# -------------------------------------------------------------------------------------
# the relations between covariates, and of y with them
# -------------------------------------------------------------------------------------


def _measure_relations(
    columns: dict[str, np.ndarray], metadata: dict[str, Column], outcome: Outcome | None
) -> dict[str, float]:
    """Returns the axes that follow from the relations: those between covariates, and the largest
    relation of y with a covariate.
    """
    # first, relate all columns at once, with y as the last one
    related, related_metadata = dict(columns), dict(metadata)
    if outcome is not None:
        related['y'], related_metadata['y'] = outcome.columns['y'], outcome.metadata['y']
    relations, corrected = _relate_columns(related, related_metadata)

    # then, summarize the relations between covariates
    x = len(columns)
    between = relations[:x, :x]
    is_numeric = np.array([column.levels is None for column in metadata.values()])  # (x,)
    rho = between[np.ix_(is_numeric, is_numeric)]
    measured = _aggregate_relations(between, corrected[:x, :x], metadata)
    measured['not_monotone_p90'] = _measure_not_monotone(_select_numeric(columns, metadata), rho)

    # finally, find the covariate that y relates to most
    if outcome is not None:
        measured['y_relation'] = float(relations[x, :x].max())
    return measured


def _rank_ties(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the lowest and the highest rank of each value, from 1 to n (equal without ties)."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)  # (n,), (u,)
    highest = np.cumsum(counts)  # (u,)
    return (highest - counts + 1)[inverse], highest[inverse]  # (n,) each


def _rank_average(values: np.ndarray) -> np.ndarray:
    """Returns the rank of each value, from 1 to n (tied values share their average rank)."""
    lowest, highest = _rank_ties(values)  # (n,) each
    return (lowest + highest) / 2


def _code_column(values: np.ndarray, column: Column) -> np.ndarray:
    """Codes a column for its relations. We one-hot encode a categorical column (by the levels that
    occur), and replace any other one by its centered ranks.
    """
    if column.type == 'categorical':
        _, codes = np.unique(values, return_inverse=True)  # (n,)
        return np.eye(codes.max() + 1)[codes]  # (n, k)
    ranks = _rank_average(values)  # (n,)
    return (ranks - ranks.mean())[:, None]  # (n, 1)


def _relate_columns(
    columns: dict[str, np.ndarray], metadata: dict[str, Column]
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the relation of each pair of columns, once raw and once corrected for the number of
    levels (NaN on the diagonal). Spearman's |ρ|, the correlation ratio η and Cramér's V (1946)
    follow from the same formula, so we calculate them together:

    relation = √(φ²/min(d_i, d_j)), with φ² = ρ², η² or χ²/n, and d_i the dimension of column i
    (k - 1 if it is categorical, 1 otherwise).
    """
    coded = [_code_column(columns[name], column) for name, column in metadata.items()]
    sizes = np.array([values.shape[1] for values in coded])  # (x,)
    types = np.array([column.type for column in metadata.values()])  # (x,)
    is_categorical = types == 'categorical'
    dimensions = sizes - is_categorical  # (x,)
    phi_squared = _measure_phi_squared(np.hstack(coded), sizes)  # (x, x)
    relations = np.sqrt(phi_squared / np.minimum.outer(dimensions, dimensions))
    corrected = _correct_relations(phi_squared, dimensions, is_categorical, rows=len(coded[0]))
    np.fill_diagonal(relations, math.nan)
    np.fill_diagonal(corrected, math.nan)
    return relations, corrected


def _measure_phi_squared(coded: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Returns φ² of each pair of columns, with `sizes` the number of coded columns of each."""
    sums = coded.sum(axis=0)  # a level's count, and 0 for centered ranks
    squares = (coded**2).sum(axis=0)
    # we only scale the products at the end, so that a crossed design gets a φ² of exactly 0
    products = coded.T @ coded - np.outer(sums, sums) / len(coded)
    shares = products**2 / np.outer(squares, squares)
    # sum over the block of each pair
    starts = np.cumsum(sizes) - sizes  # (x,)
    return np.add.reduceat(np.add.reduceat(shares, starts, axis=0), starts, axis=1)  # (x, x)


def _correct_relations(
    phi_squared: np.ndarray, dimensions: np.ndarray, is_categorical: np.ndarray, rows: int
) -> np.ndarray:
    """Returns the relations corrected for the number of levels.

    Between unrelated columns, φ² is still about d_i d_j/(n - 1) by chance. We subtract this from φ²
    and rescale the rest, so that η can still reach 1 (and V too, if both columns have the same
    number of levels). This turns η into the root of Kelley's ε², and V into the corrected V of
    Bergsma (2013). We don't correct |ρ|, as it has no number of levels.
    """
    chance = np.outer(dimensions, dimensions) / (rows - 1)  # (x, x)
    chance[np.ix_(~is_categorical, ~is_categorical)] = 0
    shrunk = dimensions - dimensions**2 / (rows - 1)  # (x,)
    both_categorical = np.logical_and.outer(is_categorical, is_categorical)  # (x, x)
    largest = np.where(both_categorical, np.minimum.outer(shrunk, shrunk), 1 - chance)
    return np.sqrt(np.clip((phi_squared - chance) / largest, 0, None))


def _aggregate_relations(
    relations: np.ndarray, corrected: np.ndarray, metadata: dict[str, Column]
) -> dict[str, float]:
    """Returns the axes of the relations. For each type, we take the largest relation of any of its
    columns (raw). Over all types, we take the median over the pairs, and the median and P90 over
    the largest relation of each covariate (all three corrected for the number of levels).
    """
    x = len(metadata)
    # a single covariate has no other one to relate to
    if x < 2:
        return {}
    measured: dict[str, float] = {}
    largest = np.nanmax(relations, axis=1)  # (x,)
    types = np.array([column.type for column in metadata.values()])  # (x,)
    for type in np.unique(types):
        measured[f'{type}_relation_max'] = float(np.max(largest[types == type]))
    pairs = corrected[np.triu_indices(x, 1)]
    largest_corrected = np.nanmax(corrected, axis=1)  # (x,)
    measured['corrected_pair_relation_median'] = float(np.median(pairs))
    measured['corrected_relation_median'] = float(np.median(largest_corrected))
    measured['corrected_relation_p90'] = float(np.quantile(largest_corrected, 0.9))
    return measured


def _measure_not_monotone(numeric: list[np.ndarray], rho: np.ndarray) -> float:
    """Returns how much non-monotone dependence there is between the numeric covariates (e.g. a
    U-shape). Chatterjee's ξ detects any dependence of one column on another, but ρ only detects a
    monotone one. Thus, for each pair, we take the larger ξ of its two directions and subtract ρ²
    (floored at 0). The axis is the P90 over the pairs. It is near 0 if all dependence is monotone.
    """
    x = len(numeric)
    if x < 2:
        return math.nan
    # ties follow the order of the rows, so we shuffle them first (a real table may be sorted)
    shuffle = np.random.default_rng(SHUFFLE_SEED).permutation(len(numeric[0]))  # (n,)
    shuffled = np.stack(numeric, axis=1)[shuffle]  # (n, x)
    xi = _measure_xi(shuffled)  # (x, x)
    upper = np.triu_indices(x, 1)
    larger = np.maximum(xi[upper], xi.T[upper])
    excess = np.clip(larger - rho[upper] ** 2, 0, None)
    return float(np.quantile(excess, 0.9))


def _measure_xi(values: np.ndarray) -> np.ndarray:
    """Returns Chatterjee's ξ of each column (second axis) given each column (first axis). With many
    rows, it is near 0 if the two are independent, and near 1 if the first determines the second.

    ξ = 1 - n Σ_i |r_{i+1} - r_i| / (2 Σ_i l_i(n - l_i)), with the rows sorted by the first column,
    and r_i and l_i the number of rows in which the second column is at most, and at least, as large
    as in row i (Chatterjee, 2021, eq. 1.2).
    """
    rows, x = values.shape
    # first, count the rows at or below each value (r), and at or above it (l)
    below = np.empty((rows, x), dtype=np.int64)
    above = np.empty((rows, x), dtype=np.int64)
    for j in range(x):
        lowest, below[:, j] = _rank_ties(values[:, j])
        above[:, j] = rows - lowest + 1
    spread = 2 * np.sum(above.astype(np.float64) * (rows - above), axis=0)  # (x,)
    # then, sort the rows by each column and sum up the steps in r
    xi = np.empty((x, x))
    for i in range(x):
        order = np.argsort(values[:, i], kind='stable')  # (n,)
        steps = np.abs(np.diff(below[order], axis=0)).sum(axis=0)  # (x,)
        xi[i] = 1 - rows * steps / spread
    return xi


# -------------------------------------------------------------------------------------
# between covariates: the condition index and the leverage
# -------------------------------------------------------------------------------------


def _measure_condition_index(covariates: Covariates) -> float:
    """Returns how collinear the covariates are. It is 1 if they are all uncorrelated (or if there
    is only one), and grows the better the others predict one of them linearly. It is infinite if
    they are perfectly collinear (e.g. because there are more columns than rows).

    The condition index is the largest over the smallest singular value of the design. We replace
    the columns of each covariate by an orthonormal basis, so that neither its scale nor its
    reference level changes the index.
    """
    design = covariates.to_design()
    bases: list[np.ndarray] = []
    for positions in design.positions.values():
        block = design.matrix[:, positions]  # (n, size)
        basis, _ = np.linalg.qr(block - block.mean(axis=0))  # (n, size)
        bases.append(basis)
    spans = np.hstack(bases)  # (n, d - 1)
    # note that a column that is the sum of others still gets a large finite index,
    # as we store its values rounded to float32
    if np.linalg.matrix_rank(spans) < spans.shape[1]:
        return math.inf
    return float(np.linalg.cond(spans))


def _measure_leverage(numeric: list[np.ndarray]) -> float:
    """Returns whether a few rows lie far from all others, over all numeric covariates jointly.
    It is about 1 if the covariates are jointly normal, and above 1 if a few rows lie far out.

    We use Mardia's kurtosis (Mardia, 1970) relative to its value under a multivariate normal. We
    measure it on the normal scores of the columns, as the tails of a single column already have
    axes of their own.

    leverage = 1/n Σ_i d_i⁴ / (r(r + 2)), with d_i the Mahalanobis distance of row i from the mean
    and r the rank of the normal scores.
    """
    # with a single column, there is nothing to measure jointly
    if len(numeric) < 2:
        return math.nan
    # first, replace each column by its normal scores
    ranks = np.stack([_rank_average(values) for values in numeric], axis=1)  # (n, x)
    scores = _score_normal(ranks)  # (n, x)
    centered = scores - scores.mean(axis=0)  # (n, x)
    basis, _, _ = np.linalg.svd(centered, full_matrices=False)  # (n, x)
    # then, drop redundant directions (e.g. a monotone function of a column has the same scores)
    rank = np.linalg.matrix_rank(centered)
    basis = basis[:, :rank]  # (n, r)
    # finally, get the squared Mahalanobis distance of each row
    distances = len(scores) * np.sum(basis**2, axis=1)  # (n,)
    return float(np.mean(distances**2) / (rank * (rank + 2)))


def _score_normal(ranks: np.ndarray) -> np.ndarray:
    """Returns the normal score Φ⁻¹((rank - 1/2)/n) of each rank."""
    # the columns share most of their ranks, so we only score each distinct rank once
    distinct, inverse = np.unique(ranks, return_inverse=True)  # (u,), (n, x)
    quantile = NormalDist().inv_cdf
    scores = [quantile((rank - 0.5) / len(ranks)) for rank in distinct.tolist()]
    return np.array(scores)[inverse]  # (n, x)


# -------------------------------------------------------------------------------------
# the outcome
# -------------------------------------------------------------------------------------


def _measure_outcome(values: np.ndarray, column: Column) -> dict[str, float]:
    """Returns the axes of y alone."""
    statistics = _measure_column(values, column)
    if column.levels is not None:
        return {'y_level_balance': statistics['level_balance']}
    # there is only one y, so nothing can cancel out and we keep the signs
    return {f'y_{column.type}_{statistic}': value for statistic, value in statistics.items()}
