"""Checks the measures' study: the planted faults on tables small enough to check by eye,
diversity and fidelity on shared draws against the realism module, and the pass rules on
hand-set changes.
Run by hand from the repository root:

    uv run --group registry pytest experiments/realism/test_measures.py
"""

import measures
import numpy as np
import pandas as pd
import pytest
from flat import measure_pit_distance
from measures import AXES, CELLS, FAULTS, PER_AXIS, Split, Tables

from tabdgp import realism


def _tables(rng: np.random.Generator, tables: int = 60) -> Tables:
    """Normal tables on every axis, two per source, a fifth of the values missing."""
    values = rng.standard_normal((tables, len(AXES)))
    values[rng.random(values.shape) < 0.2] = np.nan
    scores = measures.score_normally(values, values)
    return Tables(
        values=values,
        scores=scores,
        faulted={structure: scores + 100 for structure in measures.STRUCTURES},
        sources=np.arange(tables) // 2,
        large=np.arange(tables) % 2 == 0,
    )


def _planted(tables: Tables, split: Split) -> dict[tuple[str, float], measures.Planted]:
    read = np.ones(len(AXES), dtype=bool)
    planted = measures.plant_faults(tables, split, read, 0)
    return {(cell.fault, cell.dose): cell for cell in planted}


@pytest.fixture(scope='module')
def tables() -> Tables:
    return _tables(np.random.default_rng(1))


@pytest.fixture(scope='module')
def split(tables: Tables) -> Split:
    return measures.split_tables(tables.sources, 0)


def test_a_normal_score_is_the_quantile_of_the_share_below_a_tie_counting_half() -> None:
    """Of 2, 4, 4 and 8, the shares are 1/8, 1/2, 1/2 and 7/8, and 9 is kept at 7/8."""
    reference = np.array([[2.0], [4.0], [4.0], [8.0]])
    scores = measures.score_normally(np.array([[2.0], [4.0], [9.0], [np.nan]]), reference)
    assert scores[:, 0].tolist() == pytest.approx([-1.150349, 0.0, 1.150349, np.nan], nan_ok=True)


def test_a_split_puts_every_source_whole_into_one_half(tables: Tables, split: Split) -> None:
    real, draws = set(tables.sources[split.real]), set(tables.sources[split.draws])
    assert real.isdisjoint(draws)
    assert len(real) == len(draws) == 15


def test_every_cell_is_planted_in_the_order_of_the_arrays(tables: Tables, split: Split) -> None:
    assert list(_planted(tables, split)) == CELLS


@pytest.mark.parametrize('fault', ['no_poisson', 'missing_axes', 'few_off_center'])
def test_what_a_dose_hits_a_larger_one_hits_too(tables: Tables, split: Split, fault: str) -> None:
    planted = _planted(tables, split)
    untouched = planted['untouched', 0.0].draws
    hit = []
    for dose in FAULTS[fault].doses:
        same = np.isclose(planted[fault, dose].draws, untouched, equal_nan=True)
        hit.append(~same)
    assert 0 < hit[0].sum() < hit[1].sum() < hit[2].sum()
    assert np.all(hit[1][hit[0]]) and np.all(hit[2][hit[1]])


def test_wrong_combinations_keep_each_axiss_values_and_where_it_is_missing(
    tables: Tables, split: Split
) -> None:
    untouched = tables.scores[split.draws]
    shuffled = _planted(tables, split)['wrong_combinations', 1.0].draws
    assert np.array_equal(np.isnan(shuffled), np.isnan(untouched))
    assert np.array_equal(np.sort(shuffled, axis=0), np.sort(untouched, axis=0), equal_nan=True)
    assert not np.array_equal(shuffled, untouched, equal_nan=True)


def test_crowding_keeps_the_draws_nearest_to_draws_of_other_sources() -> None:
    """Seven alike draws and one that shows no axis, each its own source."""
    draws = np.zeros((8, len(AXES)))
    draws[7] = np.nan
    kept = measures.crowd(draws, np.arange(8), 0.5)
    assert len(kept) == 4 and 7 not in kept


def test_alike_tables_show_every_axis_of_the_most_common_pattern() -> None:
    """Of five tables, two show axes 0 and 1 alone, one these and axis 2, one axis 0, one none.
    So three tables show both axes of the most common pattern, and are scored among themselves.
    """
    values = np.full((5, len(AXES)), np.nan)
    values[[0, 1, 2], :2] = [[1.0, 6.0], [2.0, 5.0], [3.0, 4.0]]
    values[2, 2] = values[3, 0] = 0.0
    tables = Tables(
        values=values,
        scores=measures.score_normally(values, values),
        faulted={},
        sources=np.arange(5),
        large=np.array([True, False, True, False, True]),
    )
    alike = measures.select_alike(tables)
    assert alike.values.tolist() == [[1.0, 6.0], [2.0, 5.0], [3.0, 4.0]]
    # the scores of the shares 1/6, 1/2 and 5/6
    assert alike.scores[:, 0].tolist() == pytest.approx([-0.967422, 0.0, 0.967422])
    assert alike.sources.tolist() == [0, 1, 2]
    assert alike.large.tolist() == [True, False, True]


def test_crowded_draws_are_nested_and_the_same_ones_are_widened(
    tables: Tables, split: Split
) -> None:
    planted = {(cell.fault, cell.dose): cell for cell in measures.plant_crowding(tables, split)}
    assert list(planted) == measures.CROWDED_CELLS
    kept = [set(planted['crowded', share].kept) for share in (0.75, 0.5, 0.25)]
    assert [len(rows) for rows in kept] == [22, 15, 7]
    assert kept[0] > kept[1] > kept[2]
    crowded, widened = planted['crowded', 0.5], planted['crowded_wide', 0.5]
    assert np.array_equal(widened.draws, 1.25 * crowded.draws, equal_nan=True)
    assert np.array_equal(widened.kept, crowded.kept)


def test_opposite_shifts_move_the_small_tables_draws_the_other_way(
    tables: Tables, split: Split
) -> None:
    planted = _planted(tables, split)['opposite_shifts', 0.5]
    untouched = tables.scores[split.draws]
    shown = ~np.isnan(untouched)
    assert planted.draws[shown] - untouched[shown] == pytest.approx(0.5)
    assert planted.small_draws[shown] - untouched[shown] == pytest.approx(-0.5)


def test_fidelity_on_shared_draws_is_the_modules_to_the_bit(tables: Tables, split: Split) -> None:
    real, draws = tables.scores[split.real], tables.scores[split.draws]
    sources = tables.sources[split.real]
    shared = np.broadcast_to(draws, (len(real), *draws.shape))
    expected = realism.measure_fidelity(real, shared, sources).per_table[:, 0]
    assert np.array_equal(measures.measure_fidelity(real, draws, sources), expected)


def test_diversity_on_shared_draws_is_the_modules_to_the_bit(tables: Tables, split: Split) -> None:
    """If every draw is its own source, as the draws of a generator are."""
    real, draws = tables.scores[split.real], tables.scores[split.draws]
    sources = tables.sources[split.real]
    shared = np.broadcast_to(draws, (len(real), *draws.shape))
    expected = realism.measure_diversity(real, shared, sources).per_table[:, 0]
    alone = np.arange(len(draws))
    assert np.array_equal(measures.measure_diversity(real, draws, sources, alone), expected)


def test_diversity_leaves_a_draws_own_source_out_of_its_neighbors() -> None:
    """Two pairs of twins, at 20 and 40, and a real table at 10 with others at 0, 20 and 30.
    It codes at 1/3 and the twins at 1/2 and 1, so it lies 1/6 from its nearest draw.
    A draw lies 0 from its twin, and 1/2 from the next draw if its twin is left out.
    So the real table ranks last or first among them.
    """
    real, draws = (
        np.array([[0.0], [10.0], [20.0], [30.0]]),
        np.array([[20.0], [20.0], [40.0], [40.0]]),
    )
    sources = np.arange(4)
    alone = measures.measure_diversity(real, draws, sources, np.array([0, 1, 2, 3]), neighbors=1)
    twins = measures.measure_diversity(real, draws, sources, np.array([0, 0, 1, 1]), neighbors=1)
    assert alone[1] == -1 / 2
    assert twins[1] == 1 / 2


# worked by hand on one axis: the area between the ranks' distribution function and the diagonal
WORKED_PIT_DISTANCES = [
    pytest.param([0.5], 1 / 4, id='in the middle'),
    pytest.param([0.0, 0.0], 1 / 2, id='below every draw'),
    pytest.param([0.0, 1.0], 1 / 4, id='one at each end'),
    pytest.param([1 / 8, 1 / 2, np.nan], 13 / 64, id='an unranked table is left out'),
    pytest.param([np.nan], np.nan, id='no table is ranked'),
]


@pytest.mark.parametrize(('ranks', 'expected'), WORKED_PIT_DISTANCES)
def test_the_pit_distance_is_the_area_between_the_ranks_and_the_diagonal(
    ranks: list[float], expected: float
) -> None:
    measured = measure_pit_distance(np.array(ranks)[:, None]).item()
    # BayesVet reads the ranks off a grid
    assert measured == pytest.approx(expected, abs=1e-3, nan_ok=True)


def test_pooled_ranks_count_each_draw_once_per_real_table() -> None:
    """Real 1 and 4 with the shared draws 2 and 3: the pool is 1, 4, 2, 2, 3, 3."""
    real, draws = measures._rank_pooled(np.array([[1.0], [4.0]]), np.array([[2.0], [3.0]]))
    assert real[:, 0].tolist() == pytest.approx([0.5 / 6, 5.5 / 6])
    assert draws[:, 0].tolist() == pytest.approx([2 / 6, 4 / 6])


def test_restored_values_are_the_measured_ones(tables: Tables, split: Split) -> None:
    planted = _planted(tables, split)
    restored = measures._restore_values(tables, planted['untouched', 0.0].draws)
    assert np.array_equal(restored, tables.values[split.draws], equal_nan=True)


# -------------------------------------------------------------------------------------
# the pass rules
# -------------------------------------------------------------------------------------


def _arrays(splits: int = 20) -> dict[str, np.ndarray]:
    """Untouched measures in every cell: no reaction anywhere."""
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.01, (splits, 1, len(PER_AXIS), len(AXES)))
    return {
        'per_axis': np.repeat(noise, len(CELLS), axis=1),
        'fidelity': np.repeat(rng.normal(0, 0.01, (splits, 1)), len(CELLS), axis=1),
        'diversity': np.repeat(rng.normal(0, 0.01, (splits, 1)), len(CELLS), axis=1),
        'own': np.ones((splits, len(CELLS), len(AXES)), dtype=bool),
    }


def _passes(arrays: dict[str, np.ndarray], fault: str) -> dict[tuple[str, str], list[float]]:
    """The verdicts on a fault, per check and measure."""
    return _find_passes(measures.judge_rules(arrays), fault)


def _find_passes(records: list[dict], fault: str) -> dict[tuple[str, str], list[float]]:
    records = pd.DataFrame(records)
    passes = records[(records['fault'] == fault) & (records['statistic'] == 'passes')]
    return passes.groupby(['check', 'measure'])['value'].apply(list).to_dict()


def _move(arrays: dict[str, np.ndarray], fault: str, measure: str, changes: list[float]) -> None:
    for dose, change in zip(FAULTS[fault].doses, changes):
        arrays['per_axis'][:, CELLS.index((fault, dose)), PER_AXIS.index(measure)] += change


MOVED_DISPERSIONS = [
    pytest.param([-0.1, -0.2, -0.3], [1], [1], id='falls more with every dose'),
    pytest.param([-0.1, -0.3, -0.2], [0], [1], id='falls less at the largest dose'),
    pytest.param([0.1, 0.2, 0.3], [0], [0], id='rises instead'),
    pytest.param([0.0, 0.0, 0.0], [0], [0], id='does not react'),
]


@pytest.mark.parametrize(('changes', 'dose', 'largest'), MOVED_DISPERSIONS)
def test_a_reaction_has_to_grow_with_the_dose_and_show_in_the_expected_direction(
    changes: list[float], dose: list[float], largest: list[float]
) -> None:
    arrays = _arrays()
    _move(arrays, 'too_narrow', 'dispersion', changes)
    passes = _passes(arrays, 'too_narrow')
    assert passes['dose', 'dispersion'] == dose
    assert passes['largest', 'dispersion'] == largest


def test_a_quiet_measure_fails_at_the_dose_that_moves_it_by_0_05() -> None:
    arrays = _arrays()
    _move(arrays, 'too_narrow', 'bias', [0.01, -0.04, -0.06])
    assert _passes(arrays, 'too_narrow')['quiet', 'bias'] == [1, 1, 0]


@pytest.mark.parametrize('fault', ['too_wide', 'wrong_combinations', 'missing_axes'])
def test_diversity_may_rise_but_not_fall_where_it_should_stay_quiet(fault: str) -> None:
    arrays = _arrays()
    for dose, change in zip(FAULTS[fault].doses, [0.2, -0.04, -0.06]):
        arrays['diversity'][:, CELLS.index((fault, dose))] += change
    assert _passes(arrays, fault)['quiet', 'diversity'] == [1, 1, 0]


@pytest.mark.parametrize('fault', ['crowded', 'crowded_wide'])
def test_diversity_has_to_fall_with_the_crowding(fault: str) -> None:
    """Bias moves too, which no rule reads."""
    rng = np.random.default_rng(4)
    cells = measures.CROWDED_CELLS
    arrays = {
        'per_axis': np.zeros((20, len(cells), len(PER_AXIS), 16)),
        'fidelity': np.zeros((20, len(cells))),
        'diversity': np.repeat(rng.normal(0, 0.01, (20, 1)), len(cells), axis=1),
    }
    for share, change in zip((0.75, 0.5, 0.25), (-0.1, -0.2, -0.3)):
        arrays['diversity'][:, cells.index((fault, share))] += change
        arrays['per_axis'][:, cells.index((fault, share)), PER_AXIS.index('bias')] += 1
    passes = _find_passes(measures.judge_crowding(arrays), fault)
    assert passes == {('dose', 'diversity'): [1], ('largest', 'diversity'): [1]}
    other = ({'crowded', 'crowded_wide'} - {fault}).pop()
    unmoved = _find_passes(measures.judge_crowding(arrays), other)
    assert unmoved == {('dose', 'diversity'): [0], ('largest', 'diversity'): [0]}


BACKUP_DIVERSITIES = [
    pytest.param(100, 0.0, [1], [1], id='every run passes at 0'),
    pytest.param(94, 0.0, [0], [1], id='94 of the 100 runs pass'),
    pytest.param(100, 0.05, [1], [0], id='the mean lies 5 SDs from 0'),
]


@pytest.mark.parametrize(('passing', 'shift', 'verdict', 'perfect'), BACKUP_DIVERSITIES)
def test_the_backup_check_asks_diversity_for_95_passes_around_0(
    passing: int, shift: float, verdict: list[float], perfect: list[float]
) -> None:
    estimates = shift + 0.01 * np.where(np.arange(100) % 2 == 0, 1, -1)
    verdicts = np.where(np.arange(100) < passing, 'pass', 'undetermined')
    records = measures.report_backup_diversity(estimates, verdicts)
    passes = _find_passes(records, 'untouched')
    assert passes['backup', 'diversity'] == verdict
    assert passes['perfect_value', 'diversity'] == perfect


def test_a_removed_structure_is_read_on_its_own_axes_by_the_absolute_change() -> None:
    """Half of its own axes rise and half fall, and the other axes stay."""
    arrays = _arrays()
    own = np.zeros(len(AXES), dtype=bool)
    own[:4] = True
    signs = np.where(np.arange(len(AXES)) % 2 == 0, 1, -1) * own
    for dose, change in zip(measures.SHARES, [0.1, 0.2, 0.3]):
        cell = CELLS.index(('no_poisson', dose))
        arrays['own'][:, cell] = own
        arrays['per_axis'][:, cell, PER_AXIS.index('bias')] += change * signs
    assert _passes(arrays, 'no_poisson') == {
        ('dose', 'bias'): [1],
        ('largest', 'bias'): [1],
        ('quiet', 'bias'): [1, 1, 1],
    }


def test_a_distance_beats_the_current_one_only_if_it_is_sharper_on_every_fault() -> None:
    """Pooled ranks fall twice as far on all three faults, the blocks only on two."""
    rng = np.random.default_rng(3)
    cells = 1 + 3 * len(measures.COMPARED)
    shape = (20, cells, 2, len(measures.DISTANCES), len(measures.NEIGHBORS))
    # one noise for every distance, so that only the falls differ
    noise = rng.normal(0, 0.01, (20, cells, 1, 1, 1))
    fidelity = np.broadcast_to(noise, shape).copy()
    fidelity[:, 1:] -= 0.1
    fidelity[:, 1:, :, measures.DISTANCES.index('ranks_pooled')] -= 0.1
    fidelity[:, 4:, :, measures.DISTANCES.index('ranks_among_blocks')] -= 0.1
    records = pd.DataFrame(measures.report_distances(fidelity))
    beats = records[records['statistic'] == 'beats_current'].set_index('measure')['value']
    assert beats['ranks_pooled_5'] == 1
    assert beats['ranks_among_blocks_5'] == 0
    assert beats['ranks_among_5'] == 0
