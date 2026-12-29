"""Checks the axes' study: the halves, the planted faults and the harmless changes on tables small
enough to check by eye, and each check on hand-set values. Run by hand from the repository root:

    uv run pytest experiments/fidelity/test_axes.py
"""

import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

# axes.py is a script's module, not a package's
sys.path.insert(0, str(Path(__file__).parent))

from axes import (
    change_harmlessly,
    check_moved,
    check_reliability,
    halve,
    keep_distinct,
    plant_fault,
)
from preparation import Prepared

from tabdgp.column import Column
from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome

CONTINUOUS = Column(type='continuous')


def _prepared(columns: dict[str, tuple[Column, list]], outcome: Outcome | None = None) -> Prepared:
    """A prepared table of hand-written covariates."""
    table = pd.DataFrame({name: values for name, (_, values) in columns.items()})
    metadata = {name: column for name, (column, _) in columns.items()}
    return Prepared(covariates=Covariates.from_pandas(table, metadata=metadata), outcome=outcome)


def _outcome(column: Column, values: list) -> Outcome:
    y = Column(type=column.type, levels=column.levels, role='outcome')
    return Outcome(columns={'y': np.array(values, dtype=y.dtype)}, metadata={'y': y})


def _rows(prepared: Prepared) -> list[float]:
    """The rows a table holds, by its covariate `index`."""
    return prepared.covariates.columns['index'].tolist()


INDEX = [float(row) for row in range(11)]


def test_halve_splits_the_rows_into_two_disjoint_halves_that_cover_them() -> None:
    """Each row carries its index as a covariate and as y, so a half tells which rows it holds
    and that y went with them. Eleven rows split into five and six.
    """
    prepared = _prepared({'index': (CONTINUOUS, INDEX)}, _outcome(CONTINUOUS, INDEX))
    halves = halve(prepared, np.random.default_rng(0))
    rows = [_rows(half) for half in halves]
    assert sorted(rows[0] + rows[1]) == INDEX
    assert sorted([len(rows[0]), len(rows[1])]) == [5, 6]
    assert [half.outcome.columns['y'].tolist() for half in halves] == rows
    again = halve(prepared, np.random.default_rng(0))
    assert [_rows(half) for half in again] == rows


BINARY = Column(type='binary', levels=2)
BINARY_Y = Column(type='binary', levels=2, role='outcome')
# what a half of four rows reads, by which of the rare rows 6 and 7 it holds
RARE_ROWS = {
    (): {'c': None, 'k': None, 'y': None},
    (6,): {'c': (BINARY, [0, 0, 0, 1]), 'k': (BINARY, [0, 0, 0, 1]), 'y': None},
    (7,): {
        'c': (BINARY, [0, 0, 0, 1]),
        'k': (BINARY, [0, 0, 0, 1]),
        'y': (BINARY_Y, [0, 0, 0, 1]),
    },
    (6, 7): {
        'c': (Column(type='categorical', levels=3), [0, 0, 1, 2]),
        'k': (Column(type='count'), [0, 0, 3, 7]),
        'y': (BINARY_Y, [0, 0, 0, 1]),
    },
}


def _read(prepared: Prepared) -> dict:
    """c's, k's and y's metadata and values, None for a column the table lacks."""
    covariates = prepared.covariates
    read = {}
    for name in ['c', 'k']:
        column = covariates.metadata.get(name)
        read[name] = None if column is None else (column, covariates.columns[name].tolist())
    outcome = prepared.outcome
    read['y'] = None if outcome is None else (outcome.metadata['y'], outcome.columns['y'].tolist())
    return read


def test_a_half_reads_its_columns_as_the_preparation_reads_a_table() -> None:
    """Rows 6 and 7 hold c's and k's rare values and y's rare class. A half drops a column it
    holds constant, y too, reads a column of two values as binary, whatever its type, and keeps
    a coded column's present levels in their order.
    """
    prepared = _prepared(
        {
            'index': (CONTINUOUS, INDEX[:8]),
            'c': (Column(type='categorical', levels=3), [0] * 6 + [1, 2]),
            'k': (Column(type='count'), [0] * 6 + [3, 7]),
        },
        _outcome(BINARY, [0] * 7 + [1]),
    )
    cases = {}
    for seed in range(20):
        for half in halve(prepared, np.random.default_rng(seed)):
            held = tuple(row for row in [6, 7] if row in _rows(half))
            cases[held] = _read(half)
    assert cases == RARE_ROWS


def test_a_half_without_a_varying_covariate_is_left_out_as_the_preparation_leaves_a_table() -> None:
    """A half of two rows that lacks row 3 holds c constant and keeps no covariate, which the
    preparation reads as a reason, not a table. The tiny tables of the registry have such halves.
    """
    prepared = _prepared(
        {'c': (CONTINUOUS, [0.0, 0.0, 0.0, 1.0])}, _outcome(CONTINUOUS, [0.0, 1.0, 2.0, 3.0])
    )
    halves = halve(prepared, np.random.default_rng(0))
    reasons = [half for half in halves if isinstance(half, str)]
    assert reasons == ['no covariate']


CATEGORICAL = Column(type='categorical', levels=3)


def test_normal_scores_replace_each_continuous_covariate_and_keep_its_ranks() -> None:
    """x's ranks 3, 1, 2, 4 of four take Φ⁻¹ of (rank − 1/2) / 4. w's tied ones take the two
    lowest scores, in an order the fixed shuffle sets. The categorical g and y stay as they are.
    """
    prepared = _prepared(
        {
            'x': (CONTINUOUS, [3.0, 1.0, 2.0, 10.0]),
            'w': (CONTINUOUS, [1.0, 1.0, 2.0, 5.0]),
            'g': (CATEGORICAL, [0, 1, 2, 2]),
        },
        _outcome(CONTINUOUS, [5.0, 6.0, 7.0, 9.0]),
    )
    faulted = plant_fault(prepared, 'normal_scores', np.random.default_rng(0))
    scores = [NormalDist().inv_cdf(share) for share in [1 / 8, 3 / 8, 5 / 8, 7 / 8]]
    columns = faulted.covariates.columns
    assert columns['x'] == pytest.approx([scores[2], scores[0], scores[1], scores[3]])
    assert sorted(columns['w'][:2]) == pytest.approx(scores[:2])
    assert columns['w'][2:] == pytest.approx(scores[2:])
    assert columns['g'].tolist() == [0, 1, 2, 2]
    assert faulted.outcome.columns['y'].tolist() == [5.0, 6.0, 7.0, 9.0]


def test_even_levels_cut_each_coded_covariate_into_equal_blocks_in_its_code_order() -> None:
    """Seven rows sorted by code are cut into blocks of 3, 2 and 2 at k = 3, or 4 and 3 at k = 2.
    Rows that share a code are split between blocks in the fixed shuffle's order, so only their
    counts per new code are fixed. The continuous x and y stay as they are.
    """
    prepared = _prepared(
        {
            'g': (CATEGORICAL, [0, 0, 0, 0, 0, 1, 2]),
            'o': (Column(type='ordered', levels=3), [0, 1, 1, 1, 1, 1, 2]),
            'b': (BINARY, [0, 0, 0, 0, 0, 0, 1]),
            'x': (CONTINUOUS, INDEX[:7]),
        },
        _outcome(CATEGORICAL, [0, 1, 2, 0, 1, 2, 0]),
    )
    faulted = plant_fault(prepared, 'even_levels', np.random.default_rng(0))
    columns = faulted.covariates.columns
    assert [sorted(columns['g'][:5]), columns['g'][5:].tolist()] == [[0, 0, 0, 1, 1], [2, 2]]
    assert [columns['o'][0], sorted(columns['o'][1:6]), columns['o'][6]] == [0, [0, 0, 1, 1, 2], 2]
    assert [sorted(columns['b'][:6]), columns['b'][6]] == [[0, 0, 0, 0, 1, 1], 1]
    assert columns['x'].tolist() == INDEX[:7]
    assert faulted.outcome.columns['y'].tolist() == [0, 1, 2, 0, 1, 2, 0]


def test_a_poisson_at_the_mean_replaces_each_count_covariate_and_keeps_its_ranks() -> None:
    """Zeros and sixes in turn have mean 3 and variance 9. Their Poisson keeps the mean, has
    a variance near it and puts its 1,000 smallest values at the zeros' rows.
    """
    rows = 2000
    prepared = _prepared(
        {
            'k': (Column(type='count'), [0, 6] * (rows // 2)),
            'x': (CONTINUOUS, [float(row) for row in range(rows)]),
        }
    )
    faulted = plant_fault(prepared, 'poisson', np.random.default_rng(0))
    k = faulted.covariates.columns['k']
    assert [k.mean(), k.var() / k.mean()] == pytest.approx([3, 1], abs=0.2)
    assert k[0::2].max() <= k[1::2].min()
    assert faulted.covariates.columns['x'].tolist() == list(range(rows))


def test_shuffled_covariates_keep_each_marginal_and_lose_their_order() -> None:
    """x and w hold the same values, so their own shuffles tell them apart. y stays."""
    rows = 50
    index = [float(row) for row in range(rows)]
    prepared = _prepared(
        {
            'x': (CONTINUOUS, index),
            'w': (CONTINUOUS, index),
            'g': (CATEGORICAL, [0, 1, 2, 2, 2] * (rows // 5)),
        },
        _outcome(CONTINUOUS, index),
    )
    faulted = plant_fault(prepared, 'shuffled_covariates', np.random.default_rng(0))
    columns = faulted.covariates.columns
    assert [sorted(columns['x']), sorted(columns['w'])] == [index, index]
    assert np.bincount(columns['g']).tolist() == [10, 10, 30]
    assert columns['x'].tolist() != columns['w'].tolist()
    assert columns['x'].tolist() != index
    assert faulted.outcome.columns['y'].tolist() == index


def test_y_alone_takes_the_marginal_fault_of_its_type() -> None:
    """A continuous y takes the normal scores, as x does above, and a categorical one the even
    levels, as g does. The continuous covariate stays as it is.
    """
    x = [3.0, 1.0, 2.0, 10.0]
    prepared = _prepared({'x': (CONTINUOUS, x)}, _outcome(CONTINUOUS, x))
    faulted = plant_fault(prepared, 'y_marginal', np.random.default_rng(0))
    scores = [NormalDist().inv_cdf(share) for share in [1 / 8, 3 / 8, 5 / 8, 7 / 8]]
    assert faulted.outcome.columns['y'] == pytest.approx(
        [scores[2], scores[0], scores[1], scores[3]]
    )
    assert faulted.covariates.columns['x'].tolist() == x
    prepared = _prepared({'x': (CONTINUOUS, INDEX[:7])}, _outcome(CATEGORICAL, [0] * 5 + [1, 2]))
    faulted = plant_fault(prepared, 'y_marginal', np.random.default_rng(0))
    assert np.bincount(faulted.outcome.columns['y']).tolist() == [3, 2, 2]


def test_shuffled_y_keeps_its_marginal_and_loses_its_order() -> None:
    rows = 50
    index = [float(row) for row in range(rows)]
    prepared = _prepared({'x': (CONTINUOUS, index)}, _outcome(CONTINUOUS, index))
    faulted = plant_fault(prepared, 'shuffled_y', np.random.default_rng(0))
    y = faulted.outcome.columns['y'].tolist()
    assert [sorted(y), y != index] == [index, True]
    assert faulted.covariates.columns['x'].tolist() == index


def test_permuted_rows_keep_each_row_whole() -> None:
    """Each row carries its index as two covariates and as y, which stay together."""
    rows = 50
    index = [float(row) for row in range(rows)]
    prepared = _prepared(
        {'index': (CONTINUOUS, index), 'twin': (CONTINUOUS, index)}, _outcome(CONTINUOUS, index)
    )
    changed = change_harmlessly(prepared, 'rows', np.random.default_rng(0))
    permuted = _rows(changed)
    assert [sorted(permuted), permuted != index] == [index, True]
    assert changed.covariates.columns['twin'].tolist() == permuted
    assert changed.outcome.columns['y'].tolist() == permuted


def test_permuted_columns_keep_each_columns_values() -> None:
    """Six covariates, each holding its own position, come back in another order. y stays y."""
    names = ['a', 'b', 'c', 'd', 'e', 'f']
    columns = {
        name: (CONTINUOUS, [float(position), 10.0, 20.0]) for position, name in enumerate(names)
    }
    prepared = _prepared(columns, _outcome(CONTINUOUS, INDEX[:3]))
    changed = change_harmlessly(prepared, 'columns', np.random.default_rng(0))
    permuted = list(changed.covariates.columns)
    assert [sorted(permuted), permuted != names] == [names, True]
    for name, values in changed.covariates.columns.items():
        assert values.tolist() == columns[name][1]
    assert changed.outcome.columns['y'].tolist() == INDEX[:3]


def _factor(changed: np.ndarray, original: list[float]) -> float:
    """The one factor a column was scaled by."""
    ratios = changed / np.array(original)
    assert ratios == pytest.approx(ratios[0], rel=1e-6)
    return float(ratios[0])


def test_scaled_columns_take_a_factor_each_between_a_tenth_and_ten() -> None:
    """x, w and y are continuous, each scaled by its own factor. k is a count and g is
    categorical, so neither is scaled.
    """
    values = [1.0, 2.0, 3.0, 5.0]
    prepared = _prepared(
        {
            'x': (CONTINUOUS, values),
            'w': (CONTINUOUS, values),
            'k': (Column(type='count'), [0, 1, 2, 4]),
            'g': (CATEGORICAL, [0, 1, 2, 2]),
        },
        _outcome(CONTINUOUS, values),
    )
    changed = change_harmlessly(prepared, 'scale', np.random.default_rng(0))
    columns = changed.covariates.columns
    factors = [_factor(columns[name], values) for name in ['x', 'w']]
    factors += [_factor(changed.outcome.columns['y'], values)]
    assert len(set(factors)) == 3
    assert all(0.1 <= factor <= 10 for factor in factors)
    assert [columns['k'].tolist(), columns['g'].tolist()] == [[0, 1, 2, 4], [0, 1, 2, 2]]


def _relabeling(changed: np.ndarray, original: list[int]) -> dict[int, int]:
    """Each original code's new code, the same in every row it holds."""
    relabeling = dict(zip(original, changed.tolist()))
    assert [relabeling[code] for code in original] == changed.tolist()
    return relabeling


def test_relabeled_levels_map_each_categoricals_codes_one_to_one() -> None:
    """g and y are categorical and swap their five labels. The binary b and the ordered o
    keep their codes, since a reversed order or a flipped binary is no harmless change.
    """
    codes = [0, 1, 2, 3, 4] * 2
    levels = Column(type='categorical', levels=5)
    prepared = _prepared(
        {
            'g': (levels, codes),
            'o': (Column(type='ordered', levels=5), codes),
            'b': (BINARY, [0, 1] * 5),
        },
        _outcome(levels, codes),
    )
    changed = change_harmlessly(prepared, 'relabel', np.random.default_rng(0))
    columns = changed.covariates.columns
    for relabeling in [
        _relabeling(columns['g'], codes),
        _relabeling(changed.outcome.columns['y'], codes),
    ]:
        assert [sorted(relabeling.values()), list(relabeling.values()) != codes[:5]] == [
            codes[:5],
            True,
        ]
    assert [columns['o'].tolist(), columns['b'].tolist()] == [codes, [0, 1] * 5]


def test_reliability_steps_up_spearmans_rho_between_the_halves_and_averages_the_halvings() -> None:
    """The first halving swaps two of four tables' ranks, so ρ = 1 − 6 · 2 / 60 = 0.8, stepped up
    to 2 · 0.8 / 1.8. The second leaves out the table whose half lacks the axis and swaps two of
    three, so ρ = 1 − 6 · 2 / 24 = 0.5, stepped up to 2/3.
    """
    first = [[1.0, 1.0], [2.0, 2.0], [3.0, 4.0], [4.0, 3.0]]
    second = [[1.0, 2.0], [2.0, 1.0], [3.0, 3.0], [4.0, np.nan]]
    halves = np.array([first, second]).transpose(1, 0, 2)[..., None]  # (t, h, 2, p)
    assert check_reliability(halves) == pytest.approx([(1.6 / 1.8 + 2 / 3) / 2])


# a table's value, its value moved, and its halves at two halvings
MOVED = [
    (1.0, 2.0, [(1.0, 1.5), (1.0, 2.0)]),  # 1 beyond the halves' 0.75: moved
    (1.0, 1.5, [(1.0, 1.5), (1.0, 2.0)]),  # 0.5 within 0.75
    (1.0, np.nan, [(1.0, 1.5), (1.0, 2.0)]),  # the moved table lacks the axis: left out
    (1.0, 1.0, [(2.0, 2.0), (3.0, 3.0)]),  # 0 is not beyond 0
    (0.0, 3.0, [(np.nan, 1.0), (0.0, 2.0)]),  # 3 beyond the one halving that shows the axis
    (0.0, 3.0, [(np.nan, 1.0), (0.0, np.nan)]),  # no halving shows it: left out
    (np.inf, np.inf, [(np.inf, 5.0), (3.0, 4.0)]),  # inf equal to inf has not moved
]


def test_the_share_moved_counts_the_tables_moved_beyond_their_halves_mean_difference() -> None:
    """Two of the five tables that show the axis whole, moved and in some halving move."""
    full = np.array([[table] for table, _, _ in MOVED])  # (t, p)
    moved = np.array([[value] for _, value, _ in MOVED])  # (t, p)
    halves = np.array([halvings for _, _, halvings in MOVED])[..., None]  # (t, h, 2, p)
    assert check_moved(full, moved, halves) == pytest.approx([2 / 5])


def test_distinct_keeps_the_more_reliable_of_two_twins_after_the_sizes() -> None:
    """t · 19, t · 29 and t · 31 mod 40 scramble the 40 tables t, so far that |ρ| among them and
    with t stays below 0.11. a repeats the rows, so it drops although it is the most reliable.
    b swaps c's two smallest values, and both round to 0.95, so c's larger validity keeps c.
    d and e are equal, round to 0.90 and tie in validity, so d stays as the earlier in the pool.
    g repeats the rows on 29 tables only, too few to compare.
    """
    t = np.arange(40.0)
    scrambled = {multiplier: (t * multiplier) % 40 for multiplier in [19, 29, 31]}
    swapped = scrambled[19].copy()
    swapped[[0, 19]] = swapped[[19, 0]]
    values = pd.DataFrame(
        {
            'a': t,
            'b': swapped,
            'c': scrambled[19],
            'd': scrambled[29],
            'e': scrambled[29],
            'g': np.where(t < 29, t, np.nan),
        }
    )
    sizes = pd.DataFrame({'rows': t + 10, 'design_columns': scrambled[31]})
    reliability = {'a': 0.99, 'b': 0.951, 'c': 0.949, 'd': 0.897, 'e': 0.904, 'g': 0.85}
    validity = {'a': 0.5, 'b': 0.6, 'c': 0.8, 'd': 0.7, 'e': 0.7, 'g': 0.5}
    twins = keep_distinct(values, sizes, reliability, validity)
    assert twins == {'a': 'rows', 'b': 'c', 'c': None, 'd': None, 'e': 'd', 'g': None}
