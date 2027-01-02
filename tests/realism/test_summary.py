"""The summary module's seam: measure, a table's covariates and outcome as one vector named by AXES,
each statistic worked by hand on a table small enough to check by eye.
"""

from __future__ import annotations

import math
import time

import candidates
import numpy as np
import pytest

from tabdgp.column import Column, Grouping
from tabdgp.covariates import Covariates
from tabdgp.dataset import Dataset, draw_dataset
from tabdgp.outcome import Outcome
from tabdgp.realism.summary import AXES, measure
from tabdgp.scm.hyperprior import Scm
from tests.fixtures.build import covariates_of, flat_covariates_of, outcome_of

CONTINUOUS = Column(type='continuous')
COUNT = Column(type='count')
BINARY = Column(type='binary', levels=2)
CATEGORICAL = Column(type='categorical', levels=3)


def _measured(covariates: Covariates, outcome: Outcome | None) -> dict[str, float]:
    """The summary vector by axis name."""
    return dict(zip(AXES, measure(covariates, outcome).tolist()))


def _measured_at(
    covariates: Covariates, outcome: Outcome | None, axes: dict[str, float]
) -> dict[str, float]:
    """The summary vector at the axes of `axes`, by name."""
    measured = _measured(covariates, outcome)
    return {axis: measured[axis] for axis in axes}


# central moments of [0, 0, 1, 2, 7] about its mean 2, worked by hand
M2, M3, M4 = 34 / 5, 108 / 5, 658 / 5
SKEWNESS = M3 / M2**1.5
EXCESS_KURTOSIS = M4 / M2**2 - 3  # −0.15, so its maximum is its absolute value


def test_a_continuous_column_enters_by_its_moments_and_its_quantile_skewness() -> None:
    """x1 mirrors x0, so its skewness is −x0's, and the axes read both by the absolute value.
    The kurtosis keeps its sign in the median alone.
    Kelly's skewness of x0 is |Q.90 + Q.10 − 2 Q.50| / (Q.90 − Q.10) = |5 + 0 − 2| / 5.
    """
    covariates = flat_covariates_of(
        {
            'x0': (CONTINUOUS, [0.0, 0.0, 1.0, 2.0, 7.0]),
            'x1': (CONTINUOUS, [7.0, 7.0, 6.0, 5.0, 0.0]),
        }
    )
    expected = {
        'continuous_skewness_median': SKEWNESS,
        'continuous_skewness_max': SKEWNESS,
        'continuous_excess_kurtosis_median': EXCESS_KURTOSIS,
        'continuous_excess_kurtosis_max': -EXCESS_KURTOSIS,
        'continuous_kelly_skewness_median': 0.6,
    }
    assert _measured_at(covariates, None, expected) == pytest.approx(expected)


def test_a_continuous_column_enters_by_its_ties() -> None:
    """The distinct share is rare at its low end and the mode share at its high end,
    so the one enters by its minimum over the columns and the other by its maximum.
    """
    covariates = flat_covariates_of(
        {
            'x0': (CONTINUOUS, [0.0, 0.0, 0.0, 1.0, 2.0]),
            'x1': (CONTINUOUS, [1.0, 2.0, 3.0, 4.0, 4.0]),
            'x2': (CONTINUOUS, [1.0, 2.0, 3.0, 4.0, 5.0]),
        }
    )
    expected = {
        'continuous_distinct_share_median': 0.8,
        'continuous_distinct_share_min': 0.6,
        'continuous_mode_share_median': 0.4,
        'continuous_mode_share_max': 0.6,
    }
    assert _measured_at(covariates, None, expected) == expected


def test_a_continuous_column_enters_by_sarles_bimodality_coefficient() -> None:
    """Two equal heaps at −1 and 1 over eight rows have skewness 0 and excess kurtosis −2,
    which the sample's corrections take to G1 = 0 and G2 = (9 · −2 + 6) · 7 / 30 = −2.8.
    The coefficient (G1² + 1) / (G2 + 3 · 7² / 30) is then 1 / 2.1.
    """
    covariates = flat_covariates_of({'x0': (CONTINUOUS, [-1.0] * 4 + [1.0] * 4)})
    measured = _measured(covariates, None)
    assert measured['continuous_bimodality_median'] == pytest.approx(1 / 2.1)


def test_a_count_column_enters_by_its_moments_ties_and_dispersion() -> None:
    """The dispersion is the variance 34/5 over the mean 2."""
    covariates = flat_covariates_of({'x0': (COUNT, [0, 0, 1, 2, 7])})
    expected = {
        'count_skewness_max': SKEWNESS,
        'count_excess_kurtosis_max': -EXCESS_KURTOSIS,
        'count_distinct_share_median': 0.8,
        'count_mode_share_median': 0.4,
        'count_dispersion_max': 3.4,
    }
    assert _measured_at(covariates, None, expected) == pytest.approx(expected)


ZERO_EXCESSES = [
    pytest.param(
        [0, 0, 0, 0, 1, 1, 2, 4],
        0.5 - (4 / 7) ** (4 / 3),
        id='overdispersed: a negative binomial of size 1 / 0.75 and probability 1 / 1.75',
    ),
    pytest.param(
        [1, 1, 1, 1, 2, 2, 2, 0],
        1 / 8 - np.exp(-1.25),
        id='underdispersed: a Poisson at the mean 1.25',
    ),
]


@pytest.mark.parametrize(('values', 'expected'), ZERO_EXCESSES)
def test_a_count_column_enters_by_its_zeros_beyond_a_matched_law(
    values: list[int], expected: float
) -> None:
    """The law is a negative binomial at the column's mean and variance.
    It cannot match a variance at or below the mean, so a Poisson at the mean stands in.
    """
    measured = _measured(flat_covariates_of({'x0': (COUNT, values)}), None)
    assert measured['count_zero_excess_median'] == pytest.approx(expected)


def test_a_coded_column_enters_by_its_level_shares_their_balance_and_an_ordered_ones_skewness() -> (
    None
):
    """A binary column enters by its majority alone, whose maximum finds the rarest indicator.
    x2's shares 1/2, 1/4, 1/4 have entropy 1.5 ln 2, x3's 3/4, 1/8, 1/8 have 2.25 ln 2 − 0.75 ln 3,
    each over ln 3 at k = 3. x3's codes have central moments 31/64 and 135/256.
    """
    covariates = flat_covariates_of(
        {
            'x0': (BINARY, [0, 0, 0, 0, 0, 0, 1, 1]),
            'x1': (BINARY, [0, 1, 0, 1, 0, 1, 0, 1]),
            'x2': (CATEGORICAL, [0, 0, 0, 0, 1, 1, 2, 2]),
            'x3': (Column(type='ordered', levels=3), [0, 0, 0, 0, 0, 0, 1, 2]),
        }
    )
    expected = {
        'binary_largest_level_share_max': 0.75,
        'categorical_largest_level_share_median': 0.5,
        'categorical_smallest_level_share_min': 0.25,
        'ordered_largest_level_share_median': 0.75,
        'ordered_largest_level_share_max': 0.75,
        'ordered_smallest_level_share_median': 0.125,
        'ordered_smallest_level_share_min': 0.125,
        'ordered_skewness_median': (135 / 256) / (31 / 64) ** 1.5,
        'level_balance_median': (3.75 * np.log(2) / np.log(3) - 0.75) / 2,
    }
    assert _measured_at(covariates, None, expected) == pytest.approx(expected)


# worked by hand on four rows; a column's relation is its largest with another column
RELATIONS = [
    pytest.param(
        {
            'x0': (COUNT, [1, 2, 3, 4]),
            'x1': (Column(type='ordered', levels=4), [0, 1, 3, 2]),
            'x2': (BINARY, [0, 1, 0, 1]),
        },
        {
            'count_relation_max': 0.8,
            'ordered_relation_max': 0.8,
            'binary_relation_max': 0.2**0.5,
        },
        id='ranked columns relate by |ρ|: 1 − 6 · 2/60, and with ties √0.2 for the binary column',
    ),
    pytest.param(
        {'x0': (COUNT, [1, 2, 3, 4]), 'x1': (CATEGORICAL, [0, 0, 1, 2])},
        {'count_relation_max': 0.9**0.5, 'categorical_relation_max': 0.9**0.5},
        id='a categorical column and a ranked one relate by η, 4.5 of 5 between its levels',
    ),
    pytest.param(
        {'x0': (CATEGORICAL, [0, 0, 1, 2]), 'x1': (CATEGORICAL, [0, 1, 1, 2])},
        {'categorical_relation_max': 0.625**0.5},
        id="two categorical columns relate by Cramér's V, χ² 5 at n 4 and k 3",
    ),
]


@pytest.mark.parametrize(('columns', 'expected'), RELATIONS)
def test_a_column_enters_by_its_largest_relation_with_another_column(
    columns: dict[str, tuple[Column, list[float]]], expected: dict[str, float]
) -> None:
    """Each measure is |ρ| when both columns have two levels, so the three share one scale."""
    assert _measured_at(flat_covariates_of(columns), None, expected) == pytest.approx(expected)


@pytest.mark.parametrize('replicates', [1, 7, 50])
def test_the_columns_of_a_crossed_design_relate_at_exactly_0(replicates: int) -> None:
    """A designed experiment crosses its columns evenly.
    Rounding noise in place of 0 would rank such tables by chance.
    The correction for chance takes φ² below 0 here, so this also pins its floor.
    """
    cells = np.array(list(np.ndindex(3, 7, 2, 4)) * replicates)  # (n, 4)
    types = [CATEGORICAL, Column(type='categorical', levels=7), BINARY, COUNT]
    columns = {f'x{i}': (column, cells[:, i]) for i, column in enumerate(types)}
    measured = _measured(flat_covariates_of(columns), None)
    relations = [axis for axis in AXES if 'relation' in axis and axis != 'y_relation']
    assert {measured[axis] for axis in relations if not np.isnan(measured[axis])} == {0.0}


SIX_RANKS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
CORRECTED_RELATIONS = [
    pytest.param(
        {
            'x0': (CONTINUOUS, SIX_RANKS),
            'x1': (CONTINUOUS, [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]),
            'x2': (CATEGORICAL, [0, 0, 1, 1, 2, 2]),
            'x3': (CATEGORICAL, [0, 0, 1, 2, 1, 2]),
        },
        {
            'corrected_pair_relation_median': (4 / 7) ** 0.5 / 2 + 29 / 70,
            'corrected_relation_median': (6 / 7) ** 0.5,
            'corrected_relation_p90': (6 / 7) ** 0.5,
        },
        id='|ρ| of x0 and x1, ε² 6/7 of either over x2 and 4/7 over x3, V² 1/6 of x2 and x3',
    ),
    pytest.param(
        {
            'x0': (Column(type='categorical', levels=6), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]),
            'x1': (CATEGORICAL, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
        },
        {
            'corrected_pair_relation_median': (2 / 3) ** 0.5,
            'corrected_relation_median': (2 / 3) ** 0.5,
            'corrected_relation_p90': (2 / 3) ** 0.5,
        },
        id='V² 2/3 of 6 levels that determine 3: (2 − 10/11) / (2 − 4/11), 1 only at equal levels',
    ),
]


@pytest.mark.parametrize(('columns', 'expected'), CORRECTED_RELATIONS)
def test_the_covariates_of_every_type_enter_by_their_relations_corrected_for_chance(
    columns: dict[str, tuple[Column, list[float]]], expected: dict[str, float]
) -> None:
    """A pair relates by |ρ|, the root of Kelley's ε² or Bergsma's V.
    The axes are the median over the pairs, and the median and P90 of each column's largest.
    x0 and x1 swap neighbors, so ρ = 1 − 6 · 6 / 210. x2 groups x0's ranks into sums −4, 0, 4 about
    their mean, x3 into −4, 1, 3. x2 and x3 cross in a table of χ²/n = 1, which Bergsma's correction
    takes to (1 − 4/5) / (2.2 − 1).
    """
    assert _measured_at(flat_covariates_of(columns), None, expected) == pytest.approx(expected)


def test_numeric_covariates_enter_by_the_dependence_that_a_rank_correlation_misses() -> None:
    """Sorted by x0, x1's counts at or below run 7, 5, 3, 3, 3, 5, 7 and at or above
    2, 4, 7, 7, 7, 4, 2, so Chatterjee's ξ(x0 → x1) = 1 − 7 · 8 / (2 · 44) = 4/11 at ρ = 0.
    ξ(x1 → x0) stays below whichever way the shuffle breaks x1's ties.
    """
    covariates = flat_covariates_of(
        {
            'x0': (CONTINUOUS, [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]),
            'x1': (CONTINUOUS, [4.0, 1.0, 0.0, 0.0, 0.0, 1.0, 4.0]),
        }
    )
    assert _measured(covariates, None)['not_monotone_p90'] == pytest.approx(4 / 11)


def test_a_sorted_table_shows_no_dependence_where_there_is_none() -> None:
    """A crossed design often comes sorted. Its ties in x0 then follow x1,
    so ξ(x0 → x1) would be near 1 without the shuffle.
    """
    cells = np.array(list(np.ndindex(2, 100)))  # (n, 2)
    covariates = flat_covariates_of({'x0': (COUNT, cells[:, 0]), 'x1': (COUNT, cells[:, 1])})
    assert _measured(covariates, None)['not_monotone_p90'] < 0.1


# two unit blocks at canonical correlation r have the singular values √(1 ± r),
# and 1 for the rest
CONDITION_INDICES = [
    pytest.param(
        {'x0': (CONTINUOUS, [1.0, 2.0, 3.0, 4.0]), 'x1': (CONTINUOUS, [1.0, 2.0, 4.0, 3.0])},
        3.0,
        id='two continuous columns at r 0.8, √(1.8/0.2)',
    ),
    pytest.param(
        {'x0': (CONTINUOUS, [1.0, 2.0, 3.0, 4.0]), 'x1': (CATEGORICAL, [0, 0, 1, 2])},
        ((1 + 0.9**0.5) / (1 - 0.9**0.5)) ** 0.5,
        id="a categorical column's dummies enter as their span, at η √0.9 with x0",
    ),
    pytest.param(
        {'x0': (CONTINUOUS, [1.0, 2.0, 3.0, 4.0]), 'x1': (CONTINUOUS, [2.0, 4.0, 6.0, 8.0])},
        float('inf'),
        id='a column and its multiple leave the design rank-deficient, without a finite index',
    ),
    pytest.param(
        {'x0': (CATEGORICAL, [0, 0, 1, 2])},
        float('nan'),
        id='a single covariate has no other one, so its index would always be 1',
    ),
    pytest.param(
        {
            'x0': (CONTINUOUS, [1.0, 2.0, 4.0]),
            'x1': (CONTINUOUS, [1.0, 3.0, 2.0]),
            'x2': (CONTINUOUS, [2.0, 1.0, 5.0]),
        },
        float('nan'),
        id='no more rows than design columns, so the index would always be infinite',
    ),
]


@pytest.mark.parametrize(('columns', 'expected'), CONDITION_INDICES)
def test_the_condition_index_reads_the_relations_between_covariates_alone(
    columns: dict[str, tuple[Column, list[float]]], expected: float
) -> None:
    """Each covariate's design columns are centered
    and replaced by an orthonormal basis of their span,
    so neither a column's scale nor a categorical's dropped level moves the index.
    """
    measured = _measured(flat_covariates_of(columns), None)
    assert measured['condition_index'] == pytest.approx(expected, nan_ok=True)


def test_the_leverage_is_mardias_kurtosis_of_the_normal_scores_over_its_normal_value() -> None:
    """The normal scores ±Φ⁻¹(7/8) and ±Φ⁻¹(5/8) of x0 and x1 correlate at ρ 0.757.
    The squared distances (z0² − 2ρ·z0·z1 + z1²) / (1 − ρ²), in units of the scores' variance,
    are 2.11, 0.16, 2.86 and 2.86, and their mean square 5.22 over its normal value 2 · 4 is 0.652.
    """
    covariates = flat_covariates_of(
        {'x0': (CONTINUOUS, [1.0, 2.0, 3.0, 4.0]), 'x1': (CONTINUOUS, [1.0, 2.0, 4.0, 3.0])}
    )
    measured = _measured(covariates, None)
    assert measured['leverage'] == pytest.approx(0.652379, rel=1e-6)


def test_the_leverage_is_blind_to_each_columns_marginal() -> None:
    """A monotone transformation keeps a column's ranks, so the leverage reads the rows' joint
    extremes alone and leaves a column's tails to its own statistics.
    """
    x0 = [0.3, 1.2, -0.5, 2.0, 0.9, -1.4]
    x1 = [1.0, 0.0, 2.0, 5.0, 3.0, 4.0]
    plain = flat_covariates_of({'x0': (CONTINUOUS, x0), 'x1': (CONTINUOUS, x1)})
    transformed = flat_covariates_of(
        {'x0': (CONTINUOUS, np.exp(x0).tolist()), 'x1': (CONTINUOUS, np.power(x1, 3).tolist())}
    )
    assert _measured(transformed, None)['leverage'] == _measured(plain, None)['leverage']


def test_a_monotone_function_of_a_column_leaves_the_leverage_as_it_is() -> None:
    """It has the same normal scores, so it adds no direction in which a row could lie far out."""
    columns = {
        'x0': (CONTINUOUS, [0.3, 1.2, -0.5, 2.0, 0.9, -1.4]),
        'x1': (CONTINUOUS, [1.0, 0.0, 2.0, 5.0, 3.0, 4.0]),
    }
    redundant = columns | {'x2': (CONTINUOUS, [1.0, 0.0, 8.0, 125.0, 27.0, 64.0])}
    expected = _measured(flat_covariates_of(columns), None)['leverage']
    assert _measured(flat_covariates_of(redundant), None)['leverage'] == pytest.approx(expected)


def test_y_enters_by_its_signed_skewness_its_ties_and_its_largest_relation() -> None:
    """y's ranks relate to x0's by |ρ| √0.95 and to x1's by 0.67, so y's relation is √0.95.
    x0 and x1 relate by 0.6 alone, since a covariate's relations leave y out.
    """
    covariates = flat_covariates_of(
        {
            'x0': (CONTINUOUS, [1.0, 2.0, 3.0, 4.0, 5.0]),
            'x1': (CONTINUOUS, [2.0, 1.0, 5.0, 3.0, 4.0]),
        }
    )
    expected = {
        'corrected_relation_median': 0.6,
        'y_continuous_skewness': -SKEWNESS,
        'y_continuous_distinct_share': 0.8,
        'y_continuous_mode_share': 0.4,
        'y_relation': 0.95**0.5,
    }
    measured = _measured(covariates, outcome_of(CONTINUOUS, [7.0, 7.0, 6.0, 5.0, 0.0]))
    assert {axis: measured[axis] for axis in expected} == pytest.approx(expected)


def test_ys_relation_with_a_categorical_covariate_is_not_corrected_for_its_levels() -> None:
    """η² is 4.5 of 5 between the levels, and ε² would be 0.7."""
    covariates = flat_covariates_of({'x0': (CATEGORICAL, [0, 0, 1, 2])})
    measured = _measured(covariates, outcome_of(CONTINUOUS, [1.0, 2.0, 3.0, 4.0]))
    assert measured['y_relation'] == pytest.approx(0.9**0.5)


Y_SHAPES = [
    pytest.param(
        COUNT,
        [0, 0, 1, 2, 7],
        {
            'y_count_excess_kurtosis': EXCESS_KURTOSIS,
            'y_count_dispersion': 3.4,
            'y_count_distinct_share': 0.8,
            'y_count_mode_share': 0.4,
        },
        id='count',
    ),
    pytest.param(BINARY, [0, 1, 0, 1], {'y_level_balance': 1.0}, id='binary'),
    pytest.param(
        CATEGORICAL,
        [0, 0, 1, 2],
        {'y_level_balance': 1.5 * np.log(2) / np.log(3)},
        id='categorical, whose shares 1/2, 1/4, 1/4 have entropy 1.5 ln 2',
    ),
    pytest.param(
        Column(type='ordered', levels=3),
        [2, 2, 1, 0],
        {'y_level_balance': 1.5 * np.log(2) / np.log(3)},
        id='ordered, with the same shares',
    ),
]


@pytest.mark.parametrize(('column', 'values', 'expected'), Y_SHAPES)
def test_y_enters_by_the_shape_of_its_type(
    column: Column, values: list[float], expected: dict[str, float]
) -> None:
    covariates = flat_covariates_of(
        {'x0': (CONTINUOUS, [float(row) for row in range(len(values))])}
    )
    measured = _measured_at(covariates, outcome_of(column, values), expected)
    assert measured == pytest.approx(expected)


def _axes_of(prefix: str) -> list[str]:
    """The axes whose names start with prefix."""
    return [axis for axis in AXES if axis.startswith(prefix)]


TWO_CONTINUOUS = {
    'x0': (CONTINUOUS, [1.0, 2.0, 3.0, 4.0]),
    'x1': (CONTINUOUS, [1.0, 2.0, 4.0, 3.0]),
}
# what a table cannot show is missing, never 0, which a table could show
MISSING = [
    pytest.param(TWO_CONTINUOUS, None, _axes_of('y_'), id='without y, every axis of y'),
    pytest.param(
        TWO_CONTINUOUS,
        outcome_of(CONTINUOUS, [0.0, 0.0, 1.0, 2.0]),
        [*_axes_of('count_'), *_axes_of('y_count_'), 'y_level_balance'],
        id='without a count column, every count axis',
    ),
    pytest.param(
        {'x0': (COUNT, [0, 0, 1, 2])},
        None,
        ['count_relation_max', *_axes_of('corrected_'), 'not_monotone_p90', 'leverage'],
        id='with one covariate, its relations to another and its joint extremes',
    ),
    pytest.param(
        {'x0': TWO_CONTINUOUS['x0'], 'x1': (BINARY, [0, 1, 0, 1])},
        None,
        ['leverage', 'not_monotone_p90'],
        id='with one continuous or count column, the leverage and what ρ misses',
    ),
    pytest.param(
        {'x0': (CONTINUOUS, [0.0] * 10 + [7.0])},
        None,
        ['continuous_kelly_skewness_median'],
        id="without a scale, Kelly's skewness of a column with Q.10 and Q.90 at one value",
    ),
    pytest.param(
        {'x0': (CONTINUOUS, [0.0, 1.0, 5.0])},
        None,
        ['continuous_bimodality_median'],
        id='below four rows, the bimodality, whose correction divides by n − 3',
    ),
]


@pytest.mark.parametrize(('columns', 'outcome', 'missing'), MISSING)
def test_an_axis_the_table_cannot_show_is_missing(
    columns: dict[str, tuple[Column, list[float]]], outcome: Outcome | None, missing: list[str]
) -> None:
    measured = _measured(flat_covariates_of(columns), outcome)
    assert all(np.isnan(measured[axis]) for axis in missing)


def test_a_column_without_a_statistic_leaves_it_to_the_others() -> None:
    """x0's Q.10 and Q.90 are both 0, so Kelly's skewness reads x1's |8 + 0 − 2 · 3| / 8 alone."""
    covariates = flat_covariates_of(
        {
            'x0': (CONTINUOUS, [0.0] * 10 + [7.0]),
            'x1': (CONTINUOUS, [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 20.0]),
        }
    )
    assert _measured(covariates, None)['continuous_kelly_skewness_median'] == 0.25


def test_the_grouping_factors_stay_out_of_the_vector() -> None:
    flat = covariates_of([], ['x0', 'x1'], rows=6)
    grouped = covariates_of([[0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2]], ['x0', 'x1'])
    np.testing.assert_array_equal(measure(grouped, None), measure(flat, None))


def _permute(dataset: Dataset, rng: np.random.Generator) -> tuple[Covariates, Outcome]:
    """The dataset's covariates and y with the rows shuffled, the columns in reverse order,
    and each binary or categorical column's labels permuted.
    """
    rows = rng.permutation(dataset.covariates.rows)  # (n,)
    columns: dict[str, np.ndarray] = {}
    metadata: dict[str, Column] = {}
    for name, column in reversed(dataset.metadata.items()):
        values = dataset.columns[name][rows]  # (n,)
        if column.type in ['binary', 'categorical'] and column.role != 'grouping_factor':
            labels = rng.permutation(column.levels)  # (k,)
            values = labels[values]
        columns[name] = values
        metadata[name] = column
    grouping = dataset.covariates.grouping
    codes = {name: factor_codes[rows] for name, factor_codes in grouping.codes.items()}
    covariates = Covariates(
        columns={name: values for name, values in columns.items() if name != 'y'},
        metadata={name: column for name, column in metadata.items() if name != 'y'},
        grouping=Grouping(metadata=grouping.metadata, codes=codes),
        y_score=None,
    )
    outcome = Outcome(columns={'y': columns['y']}, metadata={'y': metadata['y']})
    return covariates, outcome


@pytest.mark.parametrize('index', range(5))
@pytest.mark.parametrize('preset', ['flat', 'grouped'])
def test_the_vector_is_blind_to_the_order_of_rows_and_columns_and_to_nominal_labels(
    preset: str, index: int
) -> None:
    """A table's rows and columns have no order and a nominal column's labels name no quantity,
    so a summary that moved with them would tell two copies of one table apart.
    ξ breaks its ties by the order of the rows, so the axis that reads it is left out.
    """
    dataset = draw_dataset(0, index, getattr(Scm, preset)())
    covariates, outcome = _permute(dataset, np.random.default_rng(index))
    permuted = _measured(covariates, outcome)
    measured = _measured(dataset.covariates, dataset.outcome)
    del permuted['not_monotone_p90'], measured['not_monotone_p90']
    assert permuted == pytest.approx(measured, rel=1e-9, abs=0, nan_ok=True)


def test_without_ties_the_dependence_a_rank_correlation_misses_is_blind_to_the_row_order() -> None:
    rng = np.random.default_rng(0)
    x0, noise = rng.normal(size=(2, 50))
    x1 = x0**2 + noise / 4
    rows = rng.permutation(50)
    covariates = flat_covariates_of({'x0': (CONTINUOUS, x0), 'x1': (CONTINUOUS, x1)})
    permuted = flat_covariates_of({'x0': (CONTINUOUS, x0[rows]), 'x1': (CONTINUOUS, x1[rows])})
    measured = _measured(covariates, None)['not_monotone_p90']
    assert measured > 0
    assert _measured(permuted, None)['not_monotone_p90'] == pytest.approx(measured, rel=1e-9)


@pytest.mark.parametrize('index', range(3))
@pytest.mark.parametrize('preset', ['flat', 'grouped'])
def test_a_drawn_dataset_and_its_table_read_back_give_one_vector(preset: str, index: int) -> None:
    """The realism checks measure real tables through from_pandas and draws as they come,
    so the two routes have to agree bit for bit.
    """
    dataset = draw_dataset(0, index, getattr(Scm, preset)())
    table = dataset.to_pandas()
    covariates = Covariates.from_pandas(table, metadata=dataset.metadata)
    outcome = Outcome.from_pandas(table, dataset.metadata)
    np.testing.assert_array_equal(
        measure(covariates, outcome), measure(dataset.covariates, dataset.outcome)
    )


# every type twice, as the presets draw no count covariate, and a y of each type in turn
STATED_COLUMNS = [
    *['continuous', 'continuous', 'count', 'count', 'binary', 'binary'],
    *[('categorical', 3), ('categorical', 4), ('ordered', 4), ('ordered', 5)],
]
STATED_OUTCOMES = ['continuous', 'count', 'binary', ('categorical', 3), ('ordered', 4)]


def _draw_tables() -> list[Dataset]:
    """20 tables: per preset, five of its defaults and five of the stated columns."""
    tables = []
    for preset in [Scm.flat, Scm.grouped]:
        for index, outcome in enumerate(STATED_OUTCOMES):
            stated = preset(columns=STATED_COLUMNS, outcome_column=outcome)
            tables += [draw_dataset(0, index, preset()), draw_dataset(0, index, stated)]
    return tables


def test_every_axis_is_shown_by_a_table_with_every_type() -> None:
    """An axis that we measure under another name than in AXES would be NaN on every table."""
    shown = np.zeros(len(AXES), dtype=bool)
    for index, outcome in enumerate(STATED_OUTCOMES):
        table = draw_dataset(0, index, Scm.flat(columns=STATED_COLUMNS, outcome_column=outcome))
        shown |= ~np.isnan(measure(table.covariates, table.outcome))
    assert [axis for axis, is_shown in zip(AXES, shown) if not is_shown] == []


@pytest.mark.slow
def test_the_vector_is_the_one_the_axes_were_chosen_by() -> None:
    """The study chose the axes by candidates.py's own code, so the summary's has to agree
    (up to rounding, as the summary calculates all relations by one formula).
    The condition index is the exception: where the sizes alone fix it, we leave it missing since
    #125, but the study still reads 1 or infinite.
    """
    for table in _draw_tables():
        measured = _measured(table.covariates, table.outcome)
        vector = candidates.measure(table.covariates, table.outcome)
        study = dict(zip(candidates.AXES, vector.tolist()))
        chosen = {axis: study[axis] for axis in AXES}
        if math.isnan(measured['condition_index']):
            fixed = chosen['condition_index']
            assert fixed == math.inf or fixed == pytest.approx(1)
            chosen['condition_index'] = math.nan
        assert measured == pytest.approx(chosen, rel=1e-9, abs=1e-12, nan_ok=True)


def test_a_table_of_15000_rows_and_19_design_columns_is_measured_in_under_a_second() -> None:
    """The largest table Scm.flat() draws, for the content check's thousands of draws."""
    dataset = draw_dataset(0, 0, Scm.flat(rows=15000, design_columns=19))
    start = time.perf_counter()
    measure(dataset.covariates, dataset.outcome)
    assert time.perf_counter() - start < 1
