"""summary.py measures a table into its summary vector.

To compare simulated tables with real ones, we summarize each table by a vector of statistics
(e.g. the median skewness of its continuous columns), which we call the summary axes.
Real and simulated tables are measured in the same way.
An axis that a table cannot show (e.g. the skewness of its counts, if it has none) is NaN.

pipeline:
---------
the covariates and the outcome
-> each covariate coded for its relations                          _code_column, _rank_average
-> the relation of each pair, raw and corrected for chance         _relate_covariates,
                                                                   _relate_ranks, _relate_levels
-> the statistics of each covariate, by its type                   _measure_column
   (moments, quantile skewness, bimodality and ties,               _measure_marginal
   or the shares of its levels)                                    _measure_levels
-> each statistic aggregated over the covariates of a type         _measure_shapes, _aggregate
-> the largest relations, per type and over every type             _aggregate_relations
-> the dependence of numeric covariates that ρ misses              _measure_not_monotone,
                                                                   _measure_xi
-> the condition index of the design                               _measure_condition_index
-> the leverage (how far a few rows lie from the rest)             _measure_leverage, _score_normal
-> the statistics of y and its largest relation with a covariate   _measure_outcome,
                                                                   _relate_outcome
-> the vector, in the order of AXES                                measure
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Literal, get_args

import numpy as np

from tabdgp.column import Column, ColumnType, MarginalType
from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome

Aggregate = Literal['median', 'max', 'min']
# the statistics of a covariate by its type, and their aggregates over the covariates of that type
COLUMN_STATISTICS: dict[ColumnType, dict[str, list[Aggregate]]] = {
    'continuous': {
        'skewness': ['median', 'max'],
        'excess_kurtosis': ['median', 'max'],
        'kelly_skewness': ['median'],
        'bimodality': ['median'],
        'distinct_share': ['median', 'min'],
        'mode_share': ['median', 'max'],
    },
    'count': {
        'skewness': ['max'],
        'excess_kurtosis': ['max'],
        'dispersion': ['max'],
        'distinct_share': ['median'],
        'mode_share': ['median'],
        'zero_excess': ['median'],
    },
    # the maximum finds the binary column with the rarest level
    'binary': {'largest_level_share': ['max']},
    'categorical': {'largest_level_share': ['median'], 'smallest_level_share': ['min']},
    'ordered': {
        'largest_level_share': ['median', 'max'],
        'smallest_level_share': ['median', 'min'],
        'skewness': ['median'],
    },
}
# the statistics of y by its type (a coded y has its level balance instead)
OUTCOME_STATISTICS: dict[ColumnType, list[str]] = {
    'continuous': ['skewness', 'distinct_share', 'mode_share'],
    'count': ['excess_kurtosis', 'dispersion', 'distinct_share', 'mode_share'],
}
# the types with an axis for their largest relation
# (the relations over every type stand in for those of the continuous columns)
RELATED_TYPES: list[ColumnType] = ['count', 'binary', 'categorical', 'ordered']
# of the shuffle that breaks the ties of ξ (the same for all tables with as many rows)
SHUFFLE_SEED = 0

# =====================================================================================
# the axes
# =====================================================================================


def _name_axes() -> tuple[str, ...]:
    """The names of the axes in the order of the vector (family by family)."""
    axes: list[str] = []
    # a single column
    for type, statistics in COLUMN_STATISTICS.items():
        for statistic, aggregates in statistics.items():
            for aggregate in aggregates:
                axes.append(f'{type}_{statistic}_{aggregate}')
    axes.append('level_balance_median')
    # between covariates
    for type in RELATED_TYPES:
        axes.append(f'{type}_relation_max')
    axes += [
        'corrected_pair_relation_median',
        'corrected_relation_median',
        'corrected_relation_p90',
        'not_monotone_p90',
        'condition_index',
        'leverage',
    ]
    # the outcome alone
    for type, statistics in OUTCOME_STATISTICS.items():
        for statistic in statistics:
            axes.append(f'y_{type}_{statistic}')
    axes.append('y_level_balance')
    # between covariates and outcome
    axes.append('y_relation')
    return tuple(axes)


AXES = _name_axes()

# =====================================================================================
# the measure
# =====================================================================================


def measure(covariates: Covariates, outcome: Outcome | None) -> np.ndarray:
    """The summary vector of a table (in the order of AXES, NaN where it cannot show an axis)."""
    # the covariates alone, without the grouping factors
    metadata: dict[str, Column] = {}
    for name, column in covariates.metadata.items():
        if column.role == 'covariate':
            metadata[name] = column
    columns = {name: covariates.columns[name] for name in metadata}

    # the relation of each pair of covariates
    coded = [_code_column(columns[name], column) for name, column in metadata.items()]
    relations, corrected = _relate_covariates(coded)  # (x, x) each

    # the numeric covariates (continuous and count) and the |ρ| of each pair of them
    positions: list[int] = []
    numeric: list[np.ndarray] = []
    for position, (name, column) in enumerate(metadata.items()):
        if column.type in get_args(MarginalType):
            positions.append(position)
            numeric.append(columns[name].astype(np.float64))
    rho = relations[np.ix_(positions, positions)]

    measured = {
        **_measure_shapes(columns, metadata),
        **_aggregate_relations(relations, corrected, metadata),
        'not_monotone_p90': _measure_not_monotone(numeric, rho),
        'condition_index': _measure_condition_index(covariates),
        'leverage': _measure_leverage(numeric),
    }
    if outcome is not None:
        measured.update(_measure_outcome(outcome, coded))

    vector = np.full(len(AXES), math.nan)  # (p,)
    for axis, value in measured.items():
        vector[AXES.index(axis)] = value
    return vector


# -------------------------------------------------------------------------------------
# a single column
# -------------------------------------------------------------------------------------


def _measure_shapes(
    columns: dict[str, np.ndarray], metadata: dict[str, Column]
) -> dict[str, float]:
    """The statistics of each covariate, aggregated over the covariates of a type."""
    measured: dict[ColumnType, list[dict[str, float]]] = {type: [] for type in COLUMN_STATISTICS}
    for name, column in metadata.items():
        measured[column.type].append(_measure_column(columns[name], column))
    shapes: dict[str, float] = {}
    for type, statistics in COLUMN_STATISTICS.items():
        for statistic, aggregates in statistics.items():
            values = [column_statistics[statistic] for column_statistics in measured[type]]
            for aggregate in aggregates:
                axis = f'{type}_{statistic}_{aggregate}'
                shapes[axis] = _aggregate(statistic, values, aggregate)
    # the balance of a binary column would only restate its largest level share
    leveled = measured['categorical'] + measured['ordered']
    balances = [column_statistics['level_balance'] for column_statistics in leveled]
    shapes['level_balance_median'] = _aggregate('level_balance', balances, 'median')
    return shapes


def _measure_column(values: np.ndarray, column: Column) -> dict[str, float]:
    if column.levels is None:
        return _measure_marginal(values, column.type)
    return _measure_levels(values, column)


def _measure_marginal(values: np.ndarray, type: ColumnType) -> dict[str, float]:
    """The moments, quantile skewness, bimodality and ties of a continuous or count column."""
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
        statistics['dispersion'] = variance / mean
        statistics['zero_excess'] = zero_share - _expect_zero_share(mean, variance)
    return statistics


def _measure_moments(values: np.ndarray) -> tuple[float, float, float]:
    """The variance, skewness and excess kurtosis (of the population, i.e. not corrected for n)."""
    deviations = values - values.mean()  # (n,)
    m2 = np.mean(deviations**2)
    m3 = np.mean(deviations**3)
    m4 = np.mean(deviations**4)
    return float(m2), float(m3 / m2**1.5), float(m4 / m2**2 - 3)


def _measure_kelly_skewness(values: np.ndarray) -> float:
    """The absolute value of Kelly's skewness, which reads quantiles instead of moments."""
    q10, q50, q90 = np.quantile(values, [0.1, 0.5, 0.9])
    # a column with most of its rows at one value has no spread to divide by
    if q90 == q10:
        return math.nan
    return float(abs(q90 + q10 - 2 * q50) / (q90 - q10))


def _measure_bimodality(n: int, skewness: float, excess_kurtosis: float) -> float:
    """Sarle's bimodality coefficient (Pfister et al., 2013). NaN below four rows."""
    if n < 4:
        return math.nan
    # the skewness and the excess kurtosis, corrected for their bias at n rows
    g1 = skewness * math.sqrt(n * (n - 1)) / (n - 2)
    g2 = ((n + 1) * excess_kurtosis + 6) * (n - 1) / ((n - 2) * (n - 3))
    return (g1**2 + 1) / (g2 + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def _expect_zero_share(mean: float, variance: float) -> float:
    """The share of zeros expected under a negative binomial with this mean and variance."""
    # a negative binomial varies more than a Poisson, so a Poisson stands in below that
    if variance <= mean:
        return math.exp(-mean)
    # size r = m² / (v − m) and success probability m / v, so that P(0) = (m / v)^r
    return (mean / variance) ** (mean**2 / (variance - mean))


def _measure_levels(codes: np.ndarray, column: Column) -> dict[str, float]:
    """The level shares of a coded column, their balance, and the skewness of an ordered one."""
    shares = np.bincount(codes, minlength=column.levels) / len(codes)  # (k,)
    present = shares[shares > 0]
    # the balance is the entropy of the shares over the entropy of k even levels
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


def _aggregate(statistic: str, values: list[float], aggregate: Aggregate) -> float:
    """A statistic over the columns that have it (NaN if none has it)."""
    present = np.array([value for value in values if not math.isnan(value)])  # (x,)
    if len(present) == 0:
        return math.nan
    match aggregate:
        case 'median':
            # by its absolute value, as left and right skew would cancel
            if statistic == 'skewness':
                present = np.abs(present)
            return float(np.median(present))
        case 'max':
            # by its absolute value, so that a left skew or a light tail counts too
            # (only a skewness or an excess kurtosis can be negative)
            return float(np.max(np.abs(present)))
        case 'min':
            return float(np.min(present))


# -------------------------------------------------------------------------------------
# between covariates: the relations
# -------------------------------------------------------------------------------------


def _code_column(values: np.ndarray, column: Column) -> np.ndarray:
    """A categorical column one-hot over its present levels, any other by its z-scored ranks."""
    if column.type == 'categorical':
        _, codes = np.unique(values, return_inverse=True)  # (n,)
        return np.eye(codes.max() + 1)[codes]  # (n, k)
    ranks = _rank_average(values)  # (n,)
    return (ranks - ranks.mean()) / ranks.std()


def _rank_average(values: np.ndarray) -> np.ndarray:
    """The ranks from 1 to n (tied values share their average rank)."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)  # (n,), (u,)
    last = np.cumsum(counts)  # (u,) each distinct value's highest rank
    return (last - (counts - 1) / 2)[inverse]  # (n,)


def _relate_covariates(coded: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The relation of each pair, raw and corrected for what more levels explain by chance
    (NaN on the diagonal):

    - two ranked columns: |ρ| in both, as it has no levels to correct for
    - a ranked and a categorical column: the correlation ratio η, and the root of Kelley's ε²
    - two categorical columns: Cramér's V, and Bergsma's V
    """
    x = len(coded)
    rows = len(coded[0])
    relations = np.full((x, x), math.nan)
    corrected = np.full((x, x), math.nan)
    ranked = [i for i, values in enumerate(coded) if values.ndim == 1]
    leveled = [i for i, values in enumerate(coded) if values.ndim == 2]

    # the ranked columns at once (the mean product of two z-scored ranks is Spearman's ρ)
    if ranked:
        ranks = np.stack([coded[i] for i in ranked], axis=1)  # (n, r)
        rho = np.abs(ranks.T @ ranks) / rows  # (r, r)
        relations[np.ix_(ranked, ranked)] = rho
        corrected[np.ix_(ranked, ranked)] = rho

    # each categorical with the ranked columns, then with the categoricals before it
    for j in leveled:
        levels = coded[j]  # (n, k)
        if ranked:
            eta, epsilon = _relate_ranks(levels, ranks)  # (r,) each
            relations[j, ranked] = relations[ranked, j] = eta
            corrected[j, ranked] = corrected[ranked, j] = epsilon
        for i in leveled:
            if i < j:
                cramer, bergsma = _relate_levels(coded[i], levels)
                relations[i, j] = relations[j, i] = cramer
                corrected[i, j] = corrected[j, i] = bergsma

    np.fill_diagonal(relations, math.nan)
    np.fill_diagonal(corrected, math.nan)
    return relations, corrected


def _relate_ranks(levels: np.ndarray, ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The correlation ratio η of each ranked column over the levels of a categorical,
    and the root of Kelley's ε² (η² less what k levels explain by chance).
    """
    rows, k = levels.shape
    sums = levels.T @ ranks  # (k, r)
    counts = levels.sum(axis=0)  # (k,)
    # the sum of squares between the levels (of n in total, as the ranks are z-scored)
    between = np.sum(sums**2 / counts[:, None], axis=0)  # (r,)
    within = rows - between
    epsilon_squared = (between - (k - 1) * within / (rows - k)) / rows
    return np.sqrt(between / rows), np.sqrt(np.clip(epsilon_squared, 0, None))


def _relate_levels(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Cramér's V of two categoricals (Cramér, 1946), and V corrected for its bias at n rows
    (Bergsma, 2013).
    """
    rows = len(a)
    table = a.T @ b  # (r, c)
    expected = np.outer(table.sum(axis=1), table.sum(axis=0))  # (r, c), times n
    # χ²/n, which rounding can take below 0 (e.g. in a crossed design)
    phi_squared = max(float(np.sum(table**2 / expected)) - 1, 0.0)
    r, c = table.shape
    cramer = math.sqrt(phi_squared / (min(r, c) - 1))
    phi_squared_corrected = max(phi_squared - (r - 1) * (c - 1) / (rows - 1), 0.0)
    r_corrected = r - (r - 1) ** 2 / (rows - 1)
    c_corrected = c - (c - 1) ** 2 / (rows - 1)
    fewer = min(r_corrected, c_corrected) - 1
    return cramer, math.sqrt(phi_squared_corrected / fewer)


def _aggregate_relations(
    relations: np.ndarray, corrected: np.ndarray, metadata: dict[str, Column]
) -> dict[str, float]:
    """The largest relation of each type (raw), and over every type the median pair
    and the largest relation of each covariate (both corrected for chance).
    """
    x = len(metadata)
    # a single covariate has no other to relate to
    if x < 2:
        return {}
    measured: dict[str, float] = {}
    largest = np.nanmax(relations, axis=1)  # (x,)
    types = np.array([column.type for column in metadata.values()])  # (x,)
    for type in RELATED_TYPES:
        if type in types:
            measured[f'{type}_relation_max'] = float(np.max(largest[types == type]))
    pairs = corrected[np.triu_indices(x, 1)]
    largest_corrected = np.nanmax(corrected, axis=1)  # (x,)
    measured['corrected_pair_relation_median'] = float(np.median(pairs))
    measured['corrected_relation_median'] = float(np.median(largest_corrected))
    measured['corrected_relation_p90'] = float(np.quantile(largest_corrected, 0.9))
    return measured


def _measure_not_monotone(numeric: list[np.ndarray], rho: np.ndarray) -> float:
    """The dependence between numeric covariates that a rank correlation misses.
    For each pair, we subtract ρ² from the larger ξ of its two directions (floored at 0),
    and return the P90 over the pairs.
    """
    x = len(numeric)
    if x < 2:
        return math.nan
    # ξ breaks ties by the order of the rows, which may be sorted in the source
    shuffle = np.random.default_rng(SHUFFLE_SEED).permutation(len(numeric[0]))  # (n,)
    shuffled = np.stack(numeric, axis=1)[shuffle]  # (n, x)
    xi = _measure_xi(shuffled)  # (x, x)
    upper = np.triu_indices(x, 1)
    larger = np.maximum(xi[upper], xi.T[upper])
    excess = np.clip(larger - rho[upper] ** 2, 0, None)
    return float(np.quantile(excess, 0.9))


def _measure_xi(values: np.ndarray) -> np.ndarray:
    """Chatterjee's ξ of each column (second axis) on each column (first axis), with ties broken
    by the order of the rows (Chatterjee, 2021, eq. 1.2).
    """
    rows, x = values.shape
    # for each value, the number of rows at or below it, and at or above it
    below = np.empty((rows, x), dtype=np.int64)
    above = np.empty((rows, x), dtype=np.int64)
    for j in range(x):
        _, inverse, counts = np.unique(values[:, j], return_inverse=True, return_counts=True)
        last = np.cumsum(counts)  # (u,) each distinct value's highest rank
        below[:, j] = last[inverse]
        above[:, j] = (rows - last + counts)[inverse]
    spread = 2 * np.sum(above.astype(np.float64) * (rows - above), axis=0)  # (x,)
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
    """The largest over the smallest singular value of the design,
    in which each covariate enters by an orthonormal basis of its centered columns.
    """
    design = covariates.to_design()
    # this way, neither the scale of a column nor the level its dummies drop moves the index
    bases: list[np.ndarray] = []
    for positions in design.positions.values():
        block = design.matrix[:, positions]  # (n, size)
        basis, _ = np.linalg.qr(block - block.mean(axis=0))  # (n, size)
        bases.append(basis)
    spans = np.hstack(bases)  # (n, d − 1)
    singular = np.linalg.svd(spans, compute_uv=False)  # (d − 1,)
    # a rank-deficient design (e.g. more columns than rows) has no finite index. a sum of other
    # columns keeps a large finite index, as its values are rounded to float32
    if singular[-1] <= _find_tolerance(singular, spans.shape):
        return math.inf
    return float(singular[0] / singular[-1])


def _find_tolerance(singular: np.ndarray, shape: tuple[int, ...]) -> float:
    """The tolerance of numpy's matrix_rank (a singular value at or below it counts as 0)."""
    return float(singular[0] * max(shape) * np.finfo(np.float64).eps)


def _measure_leverage(numeric: list[np.ndarray]) -> float:
    """How far a few rows lie from the rest in all numeric covariates jointly.
    We use the kurtosis of Mardia (1970) on the normal scores of the columns,
    over its value under a multivariate normal.
    """
    # a single column has no joint extremes
    if len(numeric) < 2:
        return math.nan
    # the normal scores drop the marginal of each column, which has axes of its own
    ranks = np.stack([_rank_average(values) for values in numeric], axis=1)  # (n, x)
    scores = _score_normal(ranks)  # (n, x)
    centered = scores - scores.mean(axis=0)  # (n, x)
    basis, singular, _ = np.linalg.svd(centered, full_matrices=False)  # (n, x), (x,)
    # a column that is a monotone function of another has the same scores and adds no rank
    basis = basis[:, singular > _find_tolerance(singular, centered.shape)]  # (n, r)
    rank = basis.shape[1]
    # the squared Mahalanobis distance of each row (their mean square is the b₂,ₚ of Mardia, 1970)
    distances = len(scores) * np.sum(basis**2, axis=1)  # (n,)
    # under a multivariate normal of rank r, the mean square is r(r + 2)
    return float(np.mean(distances**2) / (rank * (rank + 2)))


def _score_normal(ranks: np.ndarray) -> np.ndarray:
    """The normal score Φ⁻¹((rank − 1/2) / n) of each rank."""
    # the columns share most of their ranks, so we score each distinct rank once
    distinct, inverse = np.unique(ranks, return_inverse=True)  # (u,), (n, x)
    quantile = NormalDist().inv_cdf
    scores = [quantile((rank - 0.5) / len(ranks)) for rank in distinct.tolist()]
    return np.array(scores)[inverse]  # (n, x)


# -------------------------------------------------------------------------------------
# the outcome
# -------------------------------------------------------------------------------------


def _measure_outcome(outcome: Outcome, coded: list[np.ndarray]) -> dict[str, float]:
    """The statistics of y and its largest relation with a covariate."""
    values = outcome.columns['y']  # (n,)
    column = outcome.metadata['y']
    statistics = _measure_column(values, column)
    measured: dict[str, float] = {}
    if column.levels is None:
        # the skewness and the kurtosis of y keep their signs, as there is only one y
        for statistic in OUTCOME_STATISTICS[column.type]:
            measured[f'y_{column.type}_{statistic}'] = statistics[statistic]
    else:
        measured['y_level_balance'] = statistics['level_balance']
    y = _code_column(values, column)
    measured['y_relation'] = max(_relate_outcome(y, covariate) for covariate in coded)
    return measured


def _relate_outcome(y: np.ndarray, covariate: np.ndarray) -> float:
    match y.ndim, covariate.ndim:
        case (1, 1):
            return abs(float(np.mean(y * covariate)))
        case (2, 1):
            return float(_relate_ranks(y, covariate[:, None])[0][0])
        case (1, 2):
            return float(_relate_ranks(covariate, y[:, None])[0][0])
        case _:
            return _relate_levels(y, covariate)[0]
