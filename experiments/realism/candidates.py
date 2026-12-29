"""candidates.py measures a table on the 99 candidate axes of the summary vector, from which the
axes' study (axes.py) chooses the summary's axes on real tables alone (#109).

The pool holds the summary's 73 axes without the sizes, with the review's fixes (the reference),
and 26 axes of its own (the candidates), in four families: one column, among covariates,
y alone, and covariates and y. A one-column axis aggregates one statistic over the columns of
its types, a y-alone axis reads the same statistic of y.

pipeline:
---------
the covariates and the outcome
-> each column's shape statistics, by its type                  _measure_column, _measure_marginal,
                                                                _measure_bimodality, _find_zero_share,
   (a coded column's level shares)                              _measure_levels
-> the one-column axes, each statistic over its types' columns  _aggregate_columns
-> each covariate coded for its relations                       _code_column, _rank_average
-> each pair's relation, as the reference reads it and
   corrected for chance                                         _relate_covariates,
                                                                _measure_between, _relate_tables
-> the relation axes: per type, and over pairs and partners     _aggregate_relations
-> the dependence among numeric covariates that is not monotone  _measure_not_monotone,
                                                                _count_around, _measure_xi
-> the condition index of the design, each covariate as its span  _measure_condition_index
-> the leverage: Mardia's kurtosis of the normal scores          _measure_leverage, _score_normal
-> y's shape and its relations with the covariates               _measure_outcome, _relate_outcome,
                                                                _test_rho, _test_between
-> T: y against each row's nearest neighbor in the covariates     _measure_joint, _find_nearest,
                                                                _search_tree, _search_brute
-> the vector in AXES' order, NaN where the table lacks an axis  measure
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

from tabdgp.column import Column, ColumnType
from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome

# =====================================================================================
# the axes
# =====================================================================================

Family = Literal['one column', 'among covariates', 'y alone', 'covariates and y']
# a statistic over a type's columns; the absolute values' median or maximum for a signed one
Aggregate = Literal['median', 'max', 'min', 'p10', 'p90', 'median_abs', 'max_abs']
TYPES: tuple[ColumnType, ...] = get_args(ColumnType)
FENCE = 3.0  # the outlier fence in IQRs
SHUFFLE_SEED = 0  # the fixed shuffle of the rows that breaks ξ's and T's ties
TEST_LEVEL = 0.05  # a covariate whose test against y rejects at this level tells something
# T's nearest neighbors: a tree's first answers, distances that tie, the width past which
# matrix products beat the tree, and the distances held at once by them
NEIGHBORS = 16
TIE = 1e-9  # relative
WIDE = 20  # coded dimensions
CHUNK_CELLS = 2 * 10**7


@dataclass(frozen=True)
class Axis:
    """An axis of the pool:

    - family: the review's family, which decides the fault planted to test it
    - types: the column types a one-column axis aggregates over, or y's types a y-alone axis
      reads; none for an axis of relations
    - statistic: the column statistic a one-column or y-alone axis reads
    - aggregate: how a one-column axis aggregates it over its types' columns
    """

    family: Family
    types: tuple[ColumnType, ...] = ()
    statistic: str | None = None
    aggregate: Aggregate | None = None


# the reference's statistics by column type, and their two aggregates each:
# |skewness| at its median, a share whose low end is rare at its minimum (the review's fixes)
MARGINAL_STATISTICS = [
    'skewness',
    'excess_kurtosis',
    'outlier_share',
    'zero_share',
    'distinct_share',
    'mode_share',
    'bound_excess',
]
REFERENCE_STATISTICS: dict[ColumnType, list[str]] = {
    'continuous': MARGINAL_STATISTICS,
    'count': [*MARGINAL_STATISTICS, 'dispersion'],
    'binary': ['largest_level_share'],
    'categorical': ['largest_level_share', 'smallest_level_share'],
    'ordered': ['largest_level_share', 'smallest_level_share'],
}
REFERENCE_AGGREGATES: dict[str, tuple[Aggregate, Aggregate]] = {
    'skewness': ('median_abs', 'max_abs'),
    'excess_kurtosis': ('median', 'max_abs'),
    'outlier_share': ('median', 'max'),
    'zero_share': ('median', 'max'),
    'distinct_share': ('median', 'min'),
    'mode_share': ('median', 'max'),
    'bound_excess': ('median', 'max'),
    'dispersion': ('median', 'max'),
    'largest_level_share': ('median', 'max'),
    'smallest_level_share': ('median', 'min'),
}
# an aggregate's suffix in the axis's name
SUFFIXES: dict[Aggregate, str] = {
    'median': 'median',
    'median_abs': 'median',
    'max': 'max',
    'max_abs': 'max',
    'min': 'min',
}
LEVELED: tuple[ColumnType, ...] = ('categorical', 'ordered')
CODED: tuple[ColumnType, ...] = ('binary', 'categorical', 'ordered')
NUMERIC: tuple[ColumnType, ...] = ('continuous', 'count')
# the candidates' own, in the review's order
CANDIDATES: dict[str, Axis] = {
    'continuous_kelly_skewness_median': Axis('one column', ('continuous',), 'kelly', 'median'),
    'tail': Axis('one column', ('continuous',), 'tail', 'median'),
    'outliers': Axis('one column', ('continuous',), 'outlier_share', 'p90'),
    'ties': Axis('one column', ('continuous',), 'tie_share', 'median'),
    'pile': Axis('one column', ('continuous',), 'bound_excess', 'p90'),
    'continuous_bimodality_median': Axis('one column', ('continuous',), 'bimodality', 'median'),
    'binary_rarity': Axis('one column', ('binary',), 'largest_level_share', 'median'),
    'level_balance_median': Axis('one column', LEVELED, 'balance', 'median'),
    'rarest_level': Axis('one column', LEVELED, 'rarest', 'p10'),
    'ordered_skewness_median': Axis('one column', ('ordered',), 'code_skewness', 'median'),
    'corrected_pair_relation_median': Axis('among covariates'),
    'corrected_relation_median': Axis('among covariates'),
    'corrected_relation_p90': Axis('among covariates'),
    'not_monotone_p90': Axis('among covariates'),
    'y_level_balance': Axis('y alone', CODED, 'balance'),
    'y_skew': Axis('y alone', ('continuous',), 'kelly'),
    'y_tail': Axis('y alone', ('continuous',), 'tail'),
    'y_ties': Axis('y alone', ('continuous',), 'tie_share'),
    'y_pile': Axis('y alone', ('continuous',), 'bound_excess'),
    'best_predictor': Axis('covariates and y'),
    'uninformative_share': Axis('covariates and y'),
    'signal_not_monotone': Axis('covariates and y'),
    'joint_signal': Axis('covariates and y'),
    'count_dispersion': Axis('one column', ('count',), 'dispersion', 'median'),
    'count_zero_excess_median': Axis('one column', ('count',), 'zero_excess', 'median'),
    'y_count_zero_excess': Axis('y alone', ('count',), 'zero_excess'),
}


def _define_axes() -> dict[str, Axis]:
    """The pool in its order: the reference block by block, then the candidates' own."""
    axes: dict[str, Axis] = {}
    for type, statistics in REFERENCE_STATISTICS.items():
        for statistic in statistics:
            for aggregate in REFERENCE_AGGREGATES[statistic]:
                name = f'{type}_{statistic}_{SUFFIXES[aggregate]}'
                axes[name] = Axis('one column', (type,), statistic, aggregate)
    for type in TYPES:
        axes[f'{type}_relation_median'] = Axis('among covariates')
        axes[f'{type}_relation_max'] = Axis('among covariates')
    axes['condition_index'] = Axis('among covariates')
    axes['leverage'] = Axis('among covariates')
    for type, statistics in REFERENCE_STATISTICS.items():
        for statistic in statistics:
            axes[f'y_{type}_{statistic}'] = Axis('y alone', (type,), statistic)
    axes['y_relation'] = Axis('covariates and y')
    return axes | CANDIDATES


AXES: dict[str, Axis] = _define_axes()

# =====================================================================================
# the measure
# =====================================================================================


def measure(covariates: Covariates, outcome: Outcome | None) -> np.ndarray:
    """The table's value on every axis in AXES' order, NaN where it cannot show the axis."""
    # the grouping factors are left out
    metadata: dict[str, Column] = {}
    for name, column in covariates.metadata.items():
        if column.role == 'covariate':
            metadata[name] = column
    columns = {name: covariates.columns[name] for name in metadata}
    statistics = {name: _measure_column(columns[name], column) for name, column in metadata.items()}
    coded = [_code_column(columns[name], column) for name, column in metadata.items()]
    raw, corrected = _relate_covariates(coded)
    # ξ and T break their ties by one fixed shuffle of the rows, the same at every table's size
    shuffle = np.random.default_rng(SHUFFLE_SEED).permutation(covariates.rows)  # (n,)
    numeric = [
        position for position, column in enumerate(metadata.values()) if column.type in NUMERIC
    ]
    numeric_columns = [columns[name] for name in metadata if metadata[name].type in NUMERIC]
    shuffled = [values[shuffle].astype(np.float64) for values in numeric_columns]
    measured = {
        **_aggregate_columns(statistics, metadata),
        **_aggregate_relations(raw, corrected, metadata),
        **_measure_not_monotone(shuffled, raw[np.ix_(numeric, numeric)]),
        'condition_index': _measure_condition_index(covariates),
        **_measure_leverage(numeric_columns),
    }
    if outcome is not None:
        measured |= _measure_outcome(outcome, coded, numeric, shuffled, shuffle)
    names = list(AXES)
    vector = np.full(len(names), math.nan)  # (p,)
    for axis, value in measured.items():
        vector[names.index(axis)] = value
    return vector


# -------------------------------------------------------------------------------------
# one column
# -------------------------------------------------------------------------------------


def _measure_column(values: np.ndarray, column: Column) -> dict[str, float]:
    """A column's shape statistics, NaN where a denominator is 0."""
    if column.levels is None:
        return _measure_marginal(values, column.type)
    return _measure_levels(values, column)


def _measure_marginal(values: np.ndarray, type: ColumnType) -> dict[str, float]:
    """A continuous or count column's moments, quantile shape, ties and pile at a bound."""
    values = values.astype(np.float64)  # (n,)
    rows = len(values)
    mean = values.mean()
    deviations = values - mean  # (n,)
    # the population's central moments
    m2 = np.mean(deviations**2)
    m3 = np.mean(deviations**3)
    m4 = np.mean(deviations**4)
    # numpy's default quantiles (R's type 7)
    q05, q10, q25, q50, q75, q90, q95 = np.quantile(values, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    iqr = q75 - q25
    _, counts = np.unique(values, return_counts=True)  # (u,) from the smallest value up
    distinct_share = len(counts) / rows
    # the larger end's share beyond the 1/u of a typical value, so that ties alone leave no pile
    end_share = int(max(counts[0], counts[-1])) / rows
    statistics = {
        'skewness': float(m3 / m2**1.5),
        'excess_kurtosis': float(m4 / m2**2 - 3),
        'outlier_share': math.nan,
        'zero_share': float(np.mean(values == 0)),
        'distinct_share': distinct_share,
        'mode_share': int(counts.max()) / rows,
        'bound_excess': max(end_share - 1 / len(counts), 0.0),
        'kelly': math.nan,
        'tail': math.nan,
        'tie_share': 1 - distinct_share,
        'bimodality': _measure_bimodality(rows, m2, m3, m4),
    }
    # at an IQR of 0 the fences read the ties, not the tails
    if iqr > 0:
        outside = (values < q25 - FENCE * iqr) | (values > q75 + FENCE * iqr)  # (n,)
        statistics['outlier_share'] = float(outside.mean())
        statistics['tail'] = float((q95 - q05) / iqr)
    # Kelly's skewness, the quantile analog of the third moment
    if q90 > q10:
        statistics['kelly'] = float(abs(q90 + q10 - 2 * q50) / (q90 - q10))
    # a count has two or more values, none negative, so its mean is positive
    if type == 'count':
        variance = float(m2)
        statistics['dispersion'] = variance / mean
        statistics['zero_excess'] = statistics['zero_share'] - _find_zero_share(mean, variance)
    return statistics


def _measure_bimodality(rows: int, m2: float, m3: float, m4: float) -> float:
    """Sarle's bimodality coefficient on the sample's bias-corrected skewness and kurtosis
    (Pfister et al., 2013), NaN below four rows.
    """
    n = rows
    if n < 4:
        return math.nan
    skewness = m3 / m2**1.5 * math.sqrt(n * (n - 1)) / (n - 2)
    kurtosis = ((n + 1) * (m4 / m2**2 - 3) + 6) * (n - 1) / ((n - 2) * (n - 3))
    return float((skewness**2 + 1) / (kurtosis + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def _find_zero_share(mean: float, variance: float) -> float:
    """The zero probability of a negative binomial at the mean and variance,
    or of a Poisson at the mean where the variance is at most the mean.
    """
    if variance <= mean:
        return math.exp(-mean)
    # size r = m² / (v − m) and success probability m / v, so that P(0) = (m / v)^r
    return (mean / variance) ** (mean**2 / (variance - mean))


def _measure_levels(codes: np.ndarray, column: Column) -> dict[str, float]:
    """A coded column's level shares, their balance and rarest level, an ordered one's skew."""
    k = column.levels
    shares = np.bincount(codes, minlength=k) / len(codes)  # (k,)
    present = shares[shares > 0]
    entropy = -np.sum(present * np.log(present))
    statistics = {
        'largest_level_share': float(shares.max()),
        'smallest_level_share': float(shares.min()),
        'balance': float(entropy / math.log(k)),
        'rarest': float(k * shares.min()),
    }
    # an ordered column has two or more levels present, so its codes vary
    if column.type == 'ordered':
        values = codes.astype(np.float64)  # (n,)
        deviations = values - values.mean()  # (n,)
        m2 = np.mean(deviations**2)
        m3 = np.mean(deviations**3)
        statistics['code_skewness'] = float(abs(m3 / m2**1.5))
    return statistics


def _aggregate_columns(
    statistics: dict[str, dict[str, float]], metadata: dict[str, Column]
) -> dict[str, float]:
    """Each one-column axis: its statistic over its types' columns, none without a column."""
    measured: dict[str, float] = {}
    for name, axis in AXES.items():
        if axis.family != 'one column':
            continue
        values = []
        for column_name, column in metadata.items():
            if column.type in axis.types:
                values += [statistics[column_name][axis.statistic]]
        values = np.array(values)  # (x,)
        values = values[~np.isnan(values)]
        if len(values) > 0:
            measured[name] = _aggregate(values, axis.aggregate)
    return measured


def _aggregate(values: np.ndarray, aggregate: Aggregate) -> float:
    match aggregate:
        case 'median':
            return float(np.median(values))
        case 'max':
            return float(np.max(values))
        case 'min':
            return float(np.min(values))
        case 'p10':
            return float(np.quantile(values, 0.1))
        case 'p90':
            return float(np.quantile(values, 0.9))
        case 'median_abs':
            return float(np.median(np.abs(values)))
        case 'max_abs':
            return float(np.max(np.abs(values)))


# -------------------------------------------------------------------------------------
# the relations among the covariates
# -------------------------------------------------------------------------------------


def _code_column(values: np.ndarray, column: Column) -> np.ndarray:
    """A categorical column one-hot over its present levels, another by its z-scored ranks."""
    if column.type == 'categorical':
        _, codes = np.unique(values, return_inverse=True)  # (n,)
        return np.eye(codes.max() + 1)[codes]  # (n, k)
    ranks = _rank_average(values)  # (n,)
    return (ranks - ranks.mean()) / ranks.std()


def _rank_average(values: np.ndarray) -> np.ndarray:
    """The ranks 1 to n, tied values at their average rank."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)  # (n,), (u,)
    last = np.cumsum(counts)  # (u,) each distinct value's highest rank
    return (last - (counts - 1) / 2)[inverse]  # (n,)


def _relate_covariates(coded: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Each pair's relation as the reference reads it (|ρ|, η, Cramér's V) and corrected for
    chance (|ρ|, √ε², Bergsma's V), NaN on the diagonal.
    """
    x = len(coded)
    rows = len(coded[0])
    raw = np.full((x, x), math.nan)
    corrected = np.full((x, x), math.nan)
    ranked = [i for i, values in enumerate(coded) if values.ndim == 1]
    leveled = [i for i, values in enumerate(coded) if values.ndim == 2]
    # the ranked columns at once: the z-scores' mean product is Spearman's ρ
    if ranked:
        ranks = np.stack([coded[i] for i in ranked], axis=1)  # (n, r)
        rho = np.abs(ranks.T @ ranks) / rows  # (r, r)
        raw[np.ix_(ranked, ranked)] = rho
        corrected[np.ix_(ranked, ranked)] = rho
    for j in leveled:
        levels = coded[j]  # (n, k)
        if ranked:
            between = _measure_between(levels, ranks)  # (r,)
            raw[j, ranked] = raw[ranked, j] = np.sqrt(between / rows)
            epsilon = _correct_between(between, rows, levels.shape[1])  # (r,)
            corrected[j, ranked] = corrected[ranked, j] = np.sqrt(np.clip(epsilon, 0, None))
        for i in leveled:
            if i < j:
                cramer, bergsma = _relate_tables(coded[i].T @ levels, rows)
                raw[i, j] = raw[j, i] = cramer
                corrected[i, j] = corrected[j, i] = bergsma
    np.fill_diagonal(raw, math.nan)
    np.fill_diagonal(corrected, math.nan)
    return raw, corrected


def _measure_between(levels: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    """The z-scored ranks' sum of squares between a categorical's levels, of a total of n."""
    sums = levels.T @ ranks  # (k, r)
    counts = levels.sum(axis=0)  # (k,)
    return np.sum(sums**2 / counts[:, None], axis=0)  # (r,)


def _correct_between(between: np.ndarray, rows: int, k: int) -> np.ndarray:
    """Kelley's ε²: the share of the ranks' variance between k levels, less its chance level."""
    within = rows - between
    return (between - (k - 1) * within / (rows - k)) / rows


def _relate_tables(table: np.ndarray, rows: int) -> tuple[float, float]:
    """Cramér's V of a contingency table over present levels, and Bergsma's (2013) V corrected
    for its bias at n rows.
    """
    phi_squared = _measure_phi_squared(table)
    r, c = table.shape
    cramer = math.sqrt(phi_squared / (min(r, c) - 1))
    corrected = max(phi_squared - (r - 1) * (c - 1) / (rows - 1), 0.0)
    r_corrected = r - (r - 1) ** 2 / (rows - 1)
    c_corrected = c - (c - 1) ** 2 / (rows - 1)
    bergsma = math.sqrt(corrected / min(r_corrected - 1, c_corrected - 1))
    return cramer, bergsma


def _measure_phi_squared(table: np.ndarray) -> float:
    """χ²/n of a contingency table over present levels."""
    expected = np.outer(table.sum(axis=1), table.sum(axis=0))  # (k_a, k_b), times n
    # independent columns (a crossed design) leave rounding error below 0
    return max(float(np.sum(table**2 / expected)) - 1, 0.0)


def _aggregate_relations(
    raw: np.ndarray, corrected: np.ndarray, metadata: dict[str, Column]
) -> dict[str, float]:
    """The reference's largest relation per column over each type's columns, and the
    candidates' median pair and each column's largest relation, corrected for chance.
    """
    x = len(metadata)
    # a single covariate relates to no other
    if x < 2:
        return {}
    measured: dict[str, float] = {}
    largest_raw = np.nanmax(raw, axis=1)  # (x,)
    types = np.array([column.type for column in metadata.values()])  # (x,)
    for type in TYPES:
        values = largest_raw[types == type]
        if len(values) > 0:
            measured[f'{type}_relation_median'] = float(np.median(values))
            measured[f'{type}_relation_max'] = float(np.max(values))
    largest = np.nanmax(corrected, axis=1)  # (x,)
    measured['corrected_pair_relation_median'] = float(np.median(corrected[np.triu_indices(x, 1)]))
    measured['corrected_relation_median'] = float(np.median(largest))
    measured['corrected_relation_p90'] = float(np.quantile(largest, 0.9))
    return measured


# -------------------------------------------------------------------------------------
# ξ: the dependence that is not monotone
# -------------------------------------------------------------------------------------


def _measure_not_monotone(shuffled: list[np.ndarray], rho: np.ndarray) -> dict[str, float]:
    """The P90 over pairs of numeric covariates of max(ξ(a → b), ξ(b → a)) less ρ², floored at 0:
    the dependence a rank correlation misses.
    """
    m = len(shuffled)
    if m < 2:
        return {}
    matrix = np.stack(shuffled, axis=1)  # (n, m)
    below, above = _count_around(matrix)  # (n, m) each
    xi = np.empty((m, m))  # ξ(row → column)
    for i in range(m):
        order = np.argsort(matrix[:, i], kind='stable')  # (n,)
        xi[i] = _measure_xi(order, below, above)
    upper = np.triu_indices(m, 1)
    larger = np.maximum(xi[upper], xi.T[upper])
    excess = np.clip(larger - rho[upper] ** 2, 0, None)
    return {'not_monotone_p90': float(np.quantile(excess, 0.9))}


def _count_around(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each value's rows at or below it and at or above it, per column
    (Chatterjee's r and l).
    """
    ordered = np.sort(values, axis=0)  # (n, ...)
    rows = len(values)
    below = np.empty(values.shape, dtype=np.int64)
    above = np.empty(values.shape, dtype=np.int64)
    for j in np.ndindex(values.shape[1:]):
        column = (slice(None), *j)
        below[column] = np.searchsorted(ordered[column], values[column], side='right')
        above[column] = rows - np.searchsorted(ordered[column], values[column], side='left')
    return below, above


def _measure_xi(order: np.ndarray, below: np.ndarray, above: np.ndarray) -> np.ndarray:
    """Chatterjee's (2021, eq. 1.2) ξ of one or more columns on the column whose rows,
    ties in their shuffled order, `order` sorts.
    """
    rows = len(order)
    steps = np.abs(np.diff(below[order], axis=0)).sum(axis=0)
    spread = 2 * np.sum(above.astype(np.float64) * (rows - above), axis=0)
    return 1 - rows * steps / spread


# -------------------------------------------------------------------------------------
# the condition index and the leverage
# -------------------------------------------------------------------------------------


def _measure_condition_index(covariates: Covariates) -> float:
    """The design's largest over its smallest singular value, each covariate's columns centered
    and replaced by an orthonormal basis of their span, infinite where the design lacks rank.
    """
    # the basis makes the index blind to a column's scale and to which level the dummies drop
    design = covariates.to_design()
    bases = []
    for positions in design.positions.values():
        block = design.matrix[:, positions]  # (n, size)
        basis, _ = np.linalg.qr(block - block.mean(axis=0))  # (n, size)
        bases += [basis]
    spans = np.hstack(bases)  # (n, d − 1)
    singular = np.linalg.svd(spans, compute_uv=False)  # (d − 1,)
    if singular[-1] <= _find_tolerance(singular, spans.shape):
        return math.inf
    return float(singular[0] / singular[-1])


def _find_tolerance(singular: np.ndarray, shape: tuple[int, ...]) -> float:
    """The tolerance of numpy's matrix_rank: a singular value at or below it counts as zero."""
    return float(singular[0] * max(shape) * np.finfo(np.float64).eps)


def _measure_leverage(numeric: list[np.ndarray]) -> dict[str, float]:
    """Mardia's (1970) kurtosis b₂ of the numeric columns' normal scores over its normal value
    r(r + 2) at the scores' rank r: how far a few rows lie from the rest jointly.
    """
    # a single column has no joint extremes
    if len(numeric) < 2:
        return {}
    # the normal scores leave out each column's marginal, which its own statistics measure
    scores = np.stack([_score_normal(values) for values in numeric], axis=1)  # (n, x)
    centered = scores - scores.mean(axis=0)  # (n, x)
    basis, singular, _ = np.linalg.svd(centered, full_matrices=False)  # (n, x), (x,)
    # a monotone function of another column has its scores and adds no rank
    basis = basis[:, singular > _find_tolerance(singular, centered.shape)]  # (n, r)
    rank = basis.shape[1]
    # each row's squared Mahalanobis distance under the covariance by n
    distances = len(scores) * np.sum(basis**2, axis=1)  # (n,)
    return {'leverage': float(np.mean(distances**2) / (rank * (rank + 2)))}


def _score_normal(values: np.ndarray) -> np.ndarray:
    """Each value's normal score Φ⁻¹((rank − 1/2) / n), tied values at their average rank."""
    ranks = _rank_average(values)  # (n,)
    return stats.norm.ppf((ranks - 0.5) / len(values))  # (n,)


# -------------------------------------------------------------------------------------
# y
# -------------------------------------------------------------------------------------


def _measure_outcome(
    outcome: Outcome,
    coded: list[np.ndarray],
    numeric: list[int],
    shuffled: list[np.ndarray],
    shuffle: np.ndarray,
) -> dict[str, float]:
    """y's shape and its relations with the covariates, the ordered ones only for a y with an
    order.
    """
    y = outcome.columns['y']  # (n,)
    column = outcome.metadata['y']
    statistics = _measure_column(y, column)
    measured: dict[str, float] = {}
    for name, axis in AXES.items():
        if axis.family == 'y alone' and column.type in axis.types:
            measured[name] = statistics[axis.statistic]
    raw, corrected, p_values = _relate_outcome(_code_column(y, column), coded)  # (x,) each
    measured['y_relation'] = float(np.max(raw))
    measured['best_predictor'] = float(np.max(corrected))
    measured['uninformative_share'] = float(np.mean(p_values >= TEST_LEVEL))
    # ξ and T need an order on y, which a categorical lacks
    if column.type != 'categorical':
        below, above = _count_around(y[shuffle].astype(np.float64))  # (n,) each
        if numeric:
            xi = []
            for values in shuffled:
                order = np.argsort(values, kind='stable')  # (n,)
                xi += [float(_measure_xi(order, below, above))]
            excess = np.clip(np.array(xi) - raw[numeric] ** 2, 0, None)
            measured['signal_not_monotone'] = float(np.max(excess))
        measured['joint_signal'] = _measure_joint(below, above, coded, shuffle)
    return measured


def _relate_outcome(y: np.ndarray, coded: list[np.ndarray]) -> tuple[np.ndarray, ...]:
    """y's relation with each covariate, as the reference reads it and corrected for chance,
    and the p-value of its test of independence: Spearman's, the F test on ranks or χ².
    """
    rows = len(y)
    raw = []
    corrected = []
    p_values = []
    for covariate in coded:
        match y.ndim, covariate.ndim:
            case (1, 1):
                rho = abs(float(np.mean(y * covariate)))
                raw += [rho]
                corrected += [rho]
                p_values += [_test_rho(rho, rows)]
            case (1, 2) | (2, 1):
                levels, ranks = (y, covariate) if y.ndim == 2 else (covariate, y)
                k = levels.shape[1]
                between = float(_measure_between(levels, ranks[:, None])[0])
                epsilon = float(_correct_between(np.array(between), rows, k))
                raw += [math.sqrt(between / rows)]
                corrected += [math.sqrt(max(epsilon, 0.0))]
                p_values += [_test_between(between, rows, k)]
            case _:
                table = y.T @ covariate  # (k_y, k)
                cramer, bergsma = _relate_tables(table, rows)
                raw += [cramer]
                corrected += [bergsma]
                degrees = (table.shape[0] - 1) * (table.shape[1] - 1)
                p_values += [float(stats.chi2.sf(rows * _measure_phi_squared(table), degrees))]
    return np.array(raw), np.array(corrected), np.array(p_values)


def _test_rho(rho: float, rows: int) -> float:
    """Spearman's test of independence, by its t approximation."""
    if rho >= 1:
        return 0.0
    t = rho * math.sqrt((rows - 2) / (1 - rho**2))
    return float(2 * stats.t.sf(t, rows - 2))


def _test_between(between: float, rows: int, k: int) -> float:
    """The F test of the ranks over k levels (Conover & Iman, 1981)."""
    within = rows - between
    if within <= 0:
        return 0.0
    f = (between / (k - 1)) / (within / (rows - k))
    return float(stats.f.sf(f, k - 1, rows - k))


# -------------------------------------------------------------------------------------
# T: the joint signal
# -------------------------------------------------------------------------------------


def _measure_joint(
    below: np.ndarray, above: np.ndarray, coded: list[np.ndarray], shuffle: np.ndarray
) -> float:
    """Azadkia and Chatterjee's (2021, eq. 2.2) T(y, X) with nothing conditioned on:
    y's counts at each row against those at its nearest neighbor in the coded covariates,
    a tie to the first in the shuffled order.
    """
    rows = len(below)
    blocks = [values if values.ndim == 2 else values[:, None] for values in coded]
    points = np.hstack(blocks)[shuffle]  # (n, d')
    neighbor = _find_nearest(points)  # (n,)
    above = above.astype(np.float64)
    numerator = np.sum(rows * np.minimum(below, below[neighbor]) - above**2)
    denominator = np.sum(above * (rows - above))
    return float(numerator / denominator)


def _find_nearest(points: np.ndarray) -> np.ndarray:
    """Each row's nearest other row, exactly, a tie to the lowest row."""
    rows = len(points)
    unique, inverse = np.unique(points, axis=0, return_inverse=True)  # (u, d'), (n,)
    inverse = inverse.ravel()
    # each point's rows from the lowest up, its first and second row
    by_point = np.lexsort((np.arange(rows), inverse))  # (n,)
    starts = np.r_[0, np.flatnonzero(np.diff(inverse[by_point])) + 1]  # (u,)
    counts = np.diff(np.r_[starts, rows])  # (u,)
    first = by_point[starts]  # (u,)
    second = np.where(counts > 1, by_point[np.minimum(starts + 1, rows - 1)], -1)  # (u,)
    # a row shares its point with another: the point's first row, or its second for the first
    neighbor = np.where(first[inverse] == np.arange(rows), second[inverse], first[inverse])
    # a point of one row: the nearest other point's first row
    alone = np.flatnonzero(counts == 1)  # (a,)
    if len(alone) > 0:
        if unique.shape[1] > WIDE:
            nearest = _search_brute(unique, alone, first)
        else:
            nearest = _search_tree(unique, alone, first)
        neighbor[first[alone]] = nearest
    return neighbor


def _search_tree(unique: np.ndarray, alone: np.ndarray, first: np.ndarray) -> np.ndarray:
    """The nearest other point of each alone point by a k-d tree, as its first row,
    a tie to the lowest first row.
    """
    u = len(unique)
    tree = cKDTree(unique)
    k = min(NEIGHBORS, u)
    distances, indices = tree.query(unique[alone], k=k)  # (a, k) each, the point itself first
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    nearest = distances[:, :1]  # (a, 1)
    tied = distances <= nearest * (1 + TIE)  # (a, k − 1)
    chosen = np.where(tied, first[indices], np.iinfo(np.int64).max).min(axis=1)  # (a,)
    # a tie through the last answer may go on beyond it
    if k < u:
        for position in np.flatnonzero(tied[:, -1]):
            point = alone[position]
            radius = float(nearest[position, 0]) * (1 + TIE)
            ball = tree.query_ball_point(unique[point], radius)
            others = [index for index in ball if index != point]
            chosen[position] = first[others].min()
    return chosen


def _search_brute(unique: np.ndarray, alone: np.ndarray, first: np.ndarray) -> np.ndarray:
    """The tree's answer by matrix products, faster in many dimensions."""
    norms = np.sum(unique**2, axis=1)  # (u,)
    chunk = max(1, CHUNK_CELLS // len(unique))
    chosen = np.empty(len(alone), dtype=np.int64)
    for start in range(0, len(alone), chunk):
        points = alone[start : start + chunk]  # (c,)
        squared = norms[points, None] + norms[None] - 2 * unique[points] @ unique.T  # (c, u)
        squared[np.arange(len(points)), points] = np.inf
        nearest = squared.min(axis=1, keepdims=True)  # (c, 1)
        # squared distances tie within twice the distances' relative gap
        tied = squared <= nearest * (1 + 2 * TIE) + 1e-12  # (c, u)
        firsts = np.where(tied, first[None], np.iinfo(np.int64).max)  # (c, u)
        chosen[start : start + len(points)] = firsts.min(axis=1)
    return chosen
