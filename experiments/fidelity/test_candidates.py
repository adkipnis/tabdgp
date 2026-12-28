"""Checks the 99 candidate axes of the summary vector, each new statistic worked by hand on a
table small enough to check by eye. Run by hand from the repository root:

    uv run pytest experiments/fidelity/test_candidates.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# candidates.py is a script's module, not a package's
sys.path.insert(0, str(Path(__file__).parent))

from candidates import AXES, measure

from tabdgp import summary
from tabdgp.column import Column
from tabdgp.covariates import Covariates
from tabdgp.dataset import draw_dataset
from tabdgp.outcome import Outcome
from tabdgp.scm import Scm

CONTINUOUS = Column(type='continuous')


def _covariates(columns: dict[str, tuple[Column, list]]) -> Covariates:
    """Flat covariates of hand-written columns."""
    table = pd.DataFrame({name: values for name, (_, values) in columns.items()})
    metadata = {name: column for name, (column, _) in columns.items()}
    return Covariates.from_pandas(table, metadata=metadata)


def _measured(covariates: Covariates, outcome: Outcome | None = None) -> dict[str, float]:
    """The candidate vector by axis name."""
    return dict(zip(AXES, measure(covariates, outcome).tolist()))


def _measured_at(covariates: Covariates, axes: dict[str, float], outcome=None) -> dict:
    measured = _measured(covariates, outcome)
    return {axis: measured[axis] for axis in axes}


# eleven values whose quantiles at numpy's default fall on round numbers:
# Q.05 = Q.10 = 0, Q.25 = 0.5, Q.50 = 3, Q.75 = 5.5, Q.90 = 8, Q.95 = 14
SKEWED = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 20.0]


def test_a_continuous_column_enters_by_its_quantile_skew_tail_ties_and_pile() -> None:
    """Kelly's skew |Q.90 + Q.10 − 2 Q.50| / (Q.90 − Q.10) = 2 / 8, the tail (Q.95 − Q.05) / IQR
    = 14 / 5, the ties 1 − 9 / 11 and the pile 3 / 11 − 1 / 9 (three zeros against a typical
    value's share among nine). The fence of 3 IQRs at 20.5 leaves 20 inside.
    """
    covariates = _covariates({'x': (CONTINUOUS, SKEWED)})
    expected = {
        'continuous_kelly_skewness_median': 2 / 8,
        'tail': 14 / 5,
        'ties': 2 / 11,
        'pile': 3 / 11 - 1 / 9,
        'outliers': 0.0,
    }
    assert _measured_at(covariates, expected) == pytest.approx(expected)


def test_a_continuous_column_enters_by_sarles_bimodality_coefficient() -> None:
    """Two equal heaps at −1 and 1 over eight rows have skewness 0 and excess kurtosis −2,
    which the sample's corrections take to G1 = 0 and G2 = (9 · −2 + 6) · 7 / 30 = −2.8.
    The coefficient (G1² + 1) / (G2 + 3 · 7² / 30) is then 1 / 2.1.
    """
    covariates = _covariates({'x': (CONTINUOUS, [-1.0] * 4 + [1.0] * 4)})
    assert _measured_at(covariates, {'continuous_bimodality_median': 0})[
        'continuous_bimodality_median'
    ] == pytest.approx(1 / 2.1)


COUNTS = [
    pytest.param(
        [0, 0, 0, 0, 1, 1, 2, 4],
        1.75,
        0.5 - (4 / 7) ** (4 / 3),
        id='overdispersed: a negative binomial of size 1 / 0.75 and probability 1 / 1.75',
    ),
    pytest.param(
        [1, 1, 1, 1, 2, 2, 2, 0],
        0.35,
        1 / 8 - np.exp(-1.25),
        id='underdispersed: a Poisson at the mean 1.25',
    ),
]


@pytest.mark.parametrize(('values', 'dispersion', 'zero_excess'), COUNTS)
def test_a_count_column_enters_by_its_dispersion_and_its_zeros_beyond_a_matched_law(
    values: list[int], dispersion: float, zero_excess: float
) -> None:
    """The zeros are read against a negative binomial at the column's mean and variance,
    which a variance at or below the mean cannot match, so a Poisson at the mean stands in.
    """
    covariates = _covariates({'k': (Column(type='count'), values)})
    expected = {'count_dispersion': dispersion, 'count_zero_excess_median': zero_excess}
    assert _measured_at(covariates, expected) == pytest.approx(expected)


def test_a_coded_column_enters_by_its_balance_its_rarest_level_and_an_ordered_codes_skew() -> None:
    """c's shares 1/2, 1/4, 1/4 have entropy 1.5 ln 2, o's 3/4, 1/8, 1/8 have 2.25 ln 2 − 0.75 ln 3,
    each over ln 3 at k = 3. Their rarest levels, k times the smallest share, are 0.75 and 0.375,
    whose P10 is 0.375 + 0.1 · 0.375. o's codes have central moments 31/64 and 135/256.
    A binary column enters by its majority alone.
    """
    covariates = _covariates(
        {
            'c': (Column(type='categorical', levels=3), [0, 0, 0, 0, 1, 1, 2, 2]),
            'o': (Column(type='ordered', levels=3), [0, 0, 0, 0, 0, 0, 1, 2]),
            'b': (Column(type='binary', levels=2), [0, 0, 0, 0, 0, 0, 1, 1]),
        }
    )
    balance_c = 1.5 * np.log(2) / np.log(3)
    balance_o = (2.25 * np.log(2) - 0.75 * np.log(3)) / np.log(3)
    expected = {
        'level_balance_median': (balance_c + balance_o) / 2,
        'rarest_level': 0.4125,
        'ordered_skewness_median': (135 / 256) / (31 / 64) ** 1.5,
        'binary_rarity': 0.75,
    }
    assert _measured_at(covariates, expected) == pytest.approx(expected)


RANKS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
CATEGORICAL = Column(type='categorical', levels=3)
RELATIONS = [
    pytest.param(
        {
            'x': (CONTINUOUS, RANKS),
            'w': (CONTINUOUS, [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]),
            'g': (CATEGORICAL, [0, 0, 1, 1, 2, 2]),
            'h': (CATEGORICAL, [0, 0, 1, 2, 1, 2]),
        },
        {
            'corrected_pair_relation_median': (4 / 7) ** 0.5 / 2 + 29 / 70,
            'corrected_relation_median': (6 / 7) ** 0.5,
            'corrected_relation_p90': (6 / 7) ** 0.5,
        },
        id='|ρ| of x and w, ε² 6/7 of x or w over g and 4/7 over h, Bergsma V² 1/6 of g and h',
    ),
    pytest.param(
        {'x': (CONTINUOUS, RANKS), 'g': (CATEGORICAL, [0, 1, 2, 2, 1, 0])},
        {
            'corrected_pair_relation_median': 0.0,
            'corrected_relation_median': 0.0,
            'corrected_relation_p90': 0.0,
        },
        id='ε² floored at 0 where the levels share their ranks evenly',
    ),
]


@pytest.mark.parametrize(('columns', 'expected'), RELATIONS)
def test_the_relations_among_covariates_are_corrected_for_chance(
    columns: dict, expected: dict
) -> None:
    """A pair's relation is |ρ| of two ranked columns, Kelley's ε² of a ranked column's ranks over a
    categorical's levels (its square root) and Bergsma's V of two categoricals.
    The typical pair is the median over pairs, the nearest partner the median of each column's
    largest relation, the strongest partners its P90.
    x and w swap neighbors, so ρ = 1 − 6 · 6 / 210. g groups x's ranks into sums −4, 0, 4 about
    their mean, h into −4, 1, 3. g and h cross in a table of χ²/n = 1, which Bergsma's correction
    takes to (1 − 4/5) / (2.2 − 1).
    """
    covariates = _covariates(columns)
    assert _measured_at(covariates, expected) == pytest.approx(expected)


SYMMETRIC = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
SQUARES = [9.0, 4.0, 1.0, 0.0, 1.0, 4.0, 9.0]


def _continuous_outcome(values: list[float]) -> Outcome:
    return Outcome(
        columns={'y': np.array(values, dtype=np.float32)},
        metadata={'y': Column(type='continuous', role='outcome')},
    )


def test_xi_finds_a_dependence_that_rho_misses() -> None:
    """Sorted by x, the squares' counts at or below run 7, 5, 3, 1, 3, 5, 7 and at or above
    2, 4, 6, 7, 6, 4, 2, so Chatterjee's ξ(x → x²) = 1 − 7 · 12 / (2 · 56) = 1/4 at ρ = 0.
    ξ(x² → x) stays below whichever way the shuffle breaks the squares' ties.
    """
    covariates = _covariates({'x': (CONTINUOUS, SYMMETRIC), 'w': (CONTINUOUS, SQUARES)})
    assert _measured_at(covariates, {'not_monotone_p90': 0}) == pytest.approx(
        {'not_monotone_p90': 0.25}
    )
    covariates = _covariates({'x': (CONTINUOUS, SYMMETRIC)})
    outcome = _continuous_outcome(SQUARES)
    measured = _measured_at(covariates, {'signal_not_monotone': 0}, outcome)
    assert measured == pytest.approx({'signal_not_monotone': 0.25})


def _permute_rows(covariates: Covariates, outcome: Outcome, rows: np.ndarray):
    columns = {name: values[rows] for name, values in covariates.columns.items()}
    permuted = Covariates.from_pandas(pd.DataFrame(columns), metadata=covariates.metadata)
    return permuted, _continuous_outcome(outcome.columns['y'][rows].tolist())


def test_without_ties_xi_and_t_are_blind_to_the_row_order() -> None:
    """The row order enters ξ and T only where a tie falls to the fixed shuffle."""
    rng = np.random.default_rng(0)
    x, w, y = rng.normal(size=(3, 50))
    covariates = _covariates({'x': (CONTINUOUS, x.tolist()), 'w': (CONTINUOUS, w.tolist())})
    outcome = _continuous_outcome((x**2 + y).tolist())
    axes = {'not_monotone_p90': 0, 'signal_not_monotone': 0, 'joint_signal': 0}
    measured = _measured_at(covariates, axes, outcome)
    permuted = _permute_rows(covariates, outcome, rng.permutation(50))
    assert _measured_at(*permuted[:1], axes, permuted[1]) == pytest.approx(measured)
    assert not np.isnan(list(measured.values())).any()


def test_t_reads_y_against_each_rows_nearest_neighbor_in_the_covariates() -> None:
    """The ranks (1, 1), (2, 4), (3, 5), (4, 3), (5, 2) have the nearest neighbors 2, 3, 2, 5, 4.
    With y = x1, the counts at or below run 1 to 5 and at or above 5 to 1, so Azadkia and
    Chatterjee's T = Σ (5 min(r, r of the neighbor) − l²) / Σ l (5 − l)
    = (−20 − 6 + 1 + 16 + 19) / 20.
    """
    covariates = _covariates(
        {
            'x1': (CONTINUOUS, [1.0, 2.0, 3.0, 4.0, 5.0]),
            'x2': (CONTINUOUS, [1.0, 4.0, 5.0, 3.0, 2.0]),
        }
    )
    outcome = _continuous_outcome([1.0, 2.0, 3.0, 4.0, 5.0])
    assert _measured_at(covariates, {'joint_signal': 0}, outcome) == {'joint_signal': 0.5}


def _outcome(column: Column, values: list) -> Outcome:
    y = Column(type=column.type, levels=column.levels, role='outcome')
    return Outcome(columns={'y': np.array(values, dtype=y.dtype)}, metadata={'y': y})


Y_ALONE = [
    pytest.param(
        CONTINUOUS,
        SKEWED,
        {'y_skew': 2 / 8, 'y_tail': 14 / 5, 'y_ties': 2 / 11, 'y_pile': 3 / 11 - 1 / 9},
        id='continuous, as the covariate above',
    ),
    pytest.param(
        Column(type='count'),
        [0, 0, 0, 0, 1, 1, 2, 4],
        {'y_count_dispersion': 1.75, 'y_count_zero_excess': 0.5 - (4 / 7) ** (4 / 3)},
        id='count, as the overdispersed covariate above',
    ),
    pytest.param(
        CATEGORICAL,
        [0, 0, 0, 0, 1, 1, 2, 2],
        {'y_level_balance': 1.5 * np.log(2) / np.log(3)},
        id='categorical, as c above',
    ),
]


@pytest.mark.parametrize(('column', 'values', 'expected'), Y_ALONE)
def test_y_alone_reads_the_statistics_a_covariate_of_its_type_reads(
    column: Column, values: list, expected: dict
) -> None:
    covariates = _covariates({'x': (CONTINUOUS, [float(row) for row in range(len(values))])})
    measured = _measured_at(covariates, expected, _outcome(column, values))
    assert measured == pytest.approx(expected)


def test_y_enters_by_its_best_predictor_and_the_share_of_covariates_that_tell_nothing() -> None:
    """x swaps y's first two ranks, so ρ = 1 − 6 · 2 / 504, which Spearman's test finds.
    z has ρ = −1/21 and g's levels share y's ranks almost evenly, so neither test rejects at 0.05.
    The best predictor is the largest relation corrected for chance, g's at ε² below 0 floored.
    """
    covariates = _covariates(
        {
            'x': (CONTINUOUS, [2.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            'z': (CONTINUOUS, [8.0, 1.0, 6.0, 3.0, 2.0, 7.0, 4.0, 5.0]),
            'g': (CATEGORICAL, [0, 1, 2, 0, 1, 2, 0, 1]),
        }
    )
    outcome = _continuous_outcome([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    expected = {'best_predictor': 41 / 42, 'uninformative_share': 2 / 3}
    assert _measured_at(covariates, expected, outcome) == pytest.approx(expected)


def test_a_column_is_left_out_of_a_statistic_whose_denominator_is_0() -> None:
    """x's quartiles are both 0, so its tail and outliers have no scale and only w's count,
    but its Kelly skew |1 + 0 − 0| / (1 − 0) and its ties 1 − 3/11 still enter the medians.
    """
    covariates = _covariates({'x': (CONTINUOUS, [0.0] * 9 + [1.0, 5.0]), 'w': (CONTINUOUS, SKEWED)})
    expected = {
        'tail': 14 / 5,
        'outliers': 0.0,
        'continuous_kelly_skewness_median': (1 + 2 / 8) / 2,
        'ties': 5 / 11,
    }
    assert _measured_at(covariates, expected) == pytest.approx(expected)


def _is_missing(covariates: Covariates, outcome: Outcome | None, axes: list[str]) -> list[bool]:
    measured = _measured(covariates, outcome)
    return [np.isnan(measured[axis]) for axis in axes]


SPIKE = [0.0] * 10 + [7.0]
MISSING = [
    pytest.param(
        {'x': (CONTINUOUS, SPIKE)},
        None,
        [
            'continuous_kelly_skewness_median',
            'tail',
            'outliers',
            'corrected_pair_relation_median',
            'not_monotone_p90',
            'best_predictor',
        ],
        id='a single covariate whose Q.10 and Q.90 meet, without y',
    ),
    pytest.param(
        {
            'g': (CATEGORICAL, [0, 1, 2] * 3),
            'b': (Column(type='binary', levels=2), [0, 1] * 4 + [1]),
        },
        None,
        [
            'continuous_kelly_skewness_median',
            'continuous_bimodality_median',
            'count_dispersion',
            'ordered_skewness_median',
            'leverage',
            'not_monotone_p90',
        ],
        id='coded covariates alone',
    ),
    pytest.param(
        {'x': (CONTINUOUS, SKEWED)},
        _outcome(CATEGORICAL, [0, 1, 2] * 3 + [0, 1]),
        ['signal_not_monotone', 'joint_signal', 'y_skew', 'y_count_zero_excess'],
        id='a categorical y, which has no order',
    ),
]


@pytest.mark.parametrize(('columns', 'outcome', 'axes'), MISSING)
def test_an_axis_the_table_cannot_show_is_missing(
    columns: dict, outcome: Outcome | None, axes: list[str]
) -> None:
    assert _is_missing(_covariates(columns), outcome, axes) == [True] * len(axes)


# the reference axes the review's fixes changed: |skewness| at its median, the fence of 3 IQRs
# and no outlier share at an IQR of 0 (the minima are new names)
FIXED = [
    'continuous_skewness_median',
    'count_skewness_median',
    'continuous_outlier_share_median',
    'continuous_outlier_share_max',
    'count_outlier_share_median',
    'count_outlier_share_max',
    'y_continuous_outlier_share',
    'y_count_outlier_share',
]


@pytest.mark.parametrize('index', range(10))
@pytest.mark.parametrize('preset', ['flat', 'grouped'])
def test_the_reference_axes_the_review_left_alone_are_the_summarys_own(
    preset: str, index: int
) -> None:
    """candidates.py measures the reference anew, so the axes the fixes left alone have to agree
    with the summary's own implementation on drawn tables.
    """
    dataset = draw_dataset(0, index, getattr(Scm, preset)())
    ours = dict(zip(AXES, measure(dataset.covariates, dataset.outcome).tolist()))
    theirs = dict(zip(summary.AXES, summary.measure(dataset.covariates, dataset.outcome).tolist()))
    shared = [axis for axis in summary.AXES if axis in AXES and axis not in FIXED]
    assert len(shared) == 73 - 8 - 4  # without the four minima, which are new names
    assert [ours[axis] for axis in shared] == pytest.approx(
        [theirs[axis] for axis in shared], rel=1e-12, nan_ok=True
    )
