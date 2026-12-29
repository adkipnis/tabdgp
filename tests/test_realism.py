"""The fidelity module's seams: c2st, distances and containment,
each on two samples of summary vectors, the first two against their null.
"""

from __future__ import annotations

import numpy as np
import pytest
from bayesvet.nulls import Comparison
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from tabdgp.fidelity import (
    Nearness,
    Precision,
    Recall,
    c2st,
    containment,
    distances,
    nearness,
    precision,
    recall,
)

# worked by hand: an axis is coded as (r − ½)/N on the pooled ranks of its N observed values,
# ties at their average rank, a missing value at −1;
# the distance is the area between the two samples' distribution functions on the codes
WORKED_DISTANCES = [
    pytest.param([0.0, 1.0], [2.0, 3.0], 0.5, id='no overlap: codes 1/8, 3/8 vs 5/8, 7/8'),
    pytest.param(
        [1.0, 2.0], [2.0, np.nan], 7 / 12, id='a tie and a missing value: 1/6, 2/3 vs 2/3, −1'
    ),
    pytest.param([0.0], [1.0, 2.0], 0.5, id='unequal sizes: 1/6 vs 1/2, 5/6'),
]


@pytest.mark.parametrize(('a', 'b', 'expected'), WORKED_DISTANCES)
def test_a_distance_is_wasserstein_1_between_the_pooled_ranks(
    a: list[float], b: list[float], expected: float
) -> None:
    comparison = distances(np.array([a]).T, np.array([b]).T, np.random.default_rng(0))
    assert comparison.statistic == pytest.approx(expected)


def _tied_and_missing(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """30 and 40 datasets by 3 normal summaries rounded to 0.1, three missing on the last axis."""
    a = np.round(rng.standard_normal((30, 3)), 1)  # (s, p)
    b = np.round(rng.standard_normal((40, 3)) + [0.0, 0.5, 0.0], 1)  # (s, p)
    a[[3, 11], 2] = np.nan
    b[5, 2] = np.nan
    return a, b


def test_the_distances_of_a_fixed_pair_keep_their_values_to_the_bit() -> None:
    """The values were read off fidelity's own permutation null, before BayesVet's,
    which leaves the statistic unchanged.
    """
    a, b = _tied_and_missing(np.random.default_rng(7))
    comparison = distances(a, b, np.random.default_rng(0), permutations=1)
    assert comparison.statistic.tolist() == [
        0.06940476190476191,
        0.04047619047619047,
        0.16747512437810938,
    ]


def _normal(rng: np.random.Generator, shift: float = 0.0) -> np.ndarray:
    """100 datasets by 3 standard normal summaries, the second shifted by `shift`."""
    sample = rng.standard_normal((100, 3))  # (s, p)
    return sample + np.array([0.0, shift, 0.0])


def test_a_shift_on_one_axis_is_named_by_its_distance() -> None:
    """The per-axis distance says where two samples differ.
    Only the shifted axis leaves its null.
    """
    rng = np.random.default_rng(1)
    a, b = _normal(rng), _normal(rng, shift=1.0)
    p_values = distances(a, b, rng, permutations=199).p_value
    assert p_values[1] == 1 / 200
    assert min(p_values[0], p_values[2]) > 0.01


def _inside_null(comparison: Comparison) -> bool:
    """The statistic lies between the smallest and the largest value of its null, on every axis."""
    above_min = comparison.null.min(axis=0) <= comparison.statistic
    below_max = comparison.statistic <= comparison.null.max(axis=0)
    return bool(np.all(above_min & below_max))


def test_two_samples_of_one_distribution_stay_inside_their_distances_null() -> None:
    rng = np.random.default_rng(2)
    a, b = _normal(rng), _normal(rng)
    comparison = distances(a, b, rng, permutations=199)
    assert _inside_null(comparison)


# any sample of 1 to 20 datasets by 1 to 4 summaries, missing and infinite values included
SAMPLES = arrays(np.float64, st.tuples(st.integers(1, 20), st.integers(1, 4)))


@given(sample=SAMPLES)
def test_a_sample_lies_wholly_inside_its_own_band_from_0_to_100(sample: np.ndarray) -> None:
    """The band's ends are the sample's own smallest and largest codes,
    a missing value's −1 included.
    """
    contained = containment(sample, sample, band=(0, 100))
    assert np.all(contained.per_axis == 1) and contained.every_axis == 1


def test_containment_is_the_share_inside_the_other_band_on_each_axis_and_on_all() -> None:
    """Worked by hand at band (0, 100).
    The wide sample's missing value sits at −1, below the narrow one's band, but inside its own.
    The narrow sample lies wholly in the wide one's band, so swapping the two raises the shares.
    """
    wide = np.array([[0.0, 6.0], [1.0, 9.5], [2.0, 7.0], [np.nan, 8.0]])
    narrow = np.array([[1.0, 6.0], [2.0, 9.0]])
    wide_in_narrow = containment(wide, narrow, band=(0, 100))
    narrow_in_wide = containment(narrow, wide, band=(0, 100))
    assert wide_in_narrow.per_axis.tolist() == [0.5, 0.75] and wide_in_narrow.every_axis == 0.25
    assert narrow_in_wide.per_axis.tolist() == [1.0, 1.0] and narrow_in_wide.every_axis == 1.0


@pytest.mark.slow
def test_two_samples_of_one_distribution_score_at_chance_inside_the_c2st_null() -> None:
    rng = np.random.default_rng(3)
    a, b = _normal(rng), _normal(rng)
    comparison = c2st(a, b, rng, permutations=9)
    assert comparison.statistic == pytest.approx(0.5, abs=0.1)
    assert _inside_null(comparison)


@pytest.mark.slow
def test_a_shifted_sample_is_told_apart_above_its_whole_c2st_null() -> None:
    rng = np.random.default_rng(4)
    a, b = _normal(rng), _normal(rng, shift=1.0)
    comparison = c2st(a, b, rng, permutations=4)
    assert comparison.p_value == 1 / 5


# worked by hand: a real value's rank among its draws is the share of the draws below it,
# a tied draw counting half, over the draws that show the axis
WORKED_RANKS = [
    pytest.param(2.5, [1.0, 2.0, 3.0, 4.0], 0.5, id='two of four draws below'),
    pytest.param(2.0, [1.0, 2.0, 3.0, 4.0], 0.375, id='a tied draw counts half: (1 + 1/2)/4'),
    pytest.param(1.0, [1.0, 2.0, 3.0, 4.0], 0.125, id="a tie with the range's end: (0 + 1/2)/4"),
    pytest.param(0.0, [1.0, 2.0, 3.0, 4.0], 0.0, id='below every draw'),
    pytest.param(5.0, [1.0, 2.0, 3.0, 4.0], 1.0, id='above every draw'),
    pytest.param(2.5, [1.0, 2.0, 3.0, np.nan], 2 / 3, id='a draw that lacks the axis: 2/3'),
    pytest.param(np.nan, [1.0, 2.0, 3.0, 4.0], np.nan, id='the real table lacks the axis'),
    pytest.param(2.5, [np.nan, np.nan, np.nan, np.nan], np.nan, id='every draw lacks the axis'),
]


@pytest.mark.parametrize(('real', 'draws', 'expected'), WORKED_RANKS)
def test_a_real_value_is_ranked_among_its_paired_draws(
    real: float, draws: list[float], expected: float
) -> None:
    # ten copies of each draw, since a rank needs 20 draws
    repeated = np.repeat(draws, 10)
    paired = recall(np.array([[real]]), repeated[None, :, None])
    assert paired.ranks.item() == pytest.approx(expected, nan_ok=True)


def test_a_real_table_is_ranked_only_if_20_of_its_draws_show_the_axis() -> None:
    """Of the 25 draws, 20 show axis 0 and 19 show axis 1."""
    draws = np.zeros((1, 25, 2))
    draws[0, 20:, 0] = np.nan
    draws[0, 19:, 1] = np.nan
    ranks = recall(np.ones((1, 2)), draws).ranks
    assert ranks[0].tolist() == pytest.approx([1.0, np.nan], nan_ok=True)


def test_recall_counts_per_axis_the_tables_it_ranks_and_those_outside_their_draws() -> None:
    """Worked by hand, every table's draws at 1, 2, 3, 4 on both axes.
    Axis 0 ranks 0 and 1/2, and the third table lacks it.
    Axis 1 ranks 1/8 (a tie with the range's end, so inside), 1 and 3/8.
    """
    real = np.array([[0.0, 1.0], [2.5, 5.0], [np.nan, 2.0]])
    # five copies of each draw, since a rank needs 20 draws
    draws = np.tile(np.array([1.0, 2.0, 3.0, 4.0])[None, :, None], (3, 5, 2))
    paired = recall(real, draws)
    assert paired.tables.tolist() == [2, 3]
    assert paired.outside.tolist() == [1, 1]
    assert paired.mean_rank.tolist() == pytest.approx([0.25, 0.5])


# worked by hand on one axis: the width averages (covered − α) over the levels 0.50, ..., 0.99,
# whose mean is 0.745, and the PIT distance is the area between the ranks' distribution function
# and the diagonal
WORKED_RECALLS = [
    pytest.param([0.5], 0.0, 0.255, 1 / 4, id='in the middle: covered at every level'),
    pytest.param([0.0, 0.0], -0.5, -0.745, 1 / 2, id='below every draw: covered at none'),
    pytest.param([0.0, 1.0], 0.0, -0.745, 1 / 4, id='one at each end: centered but too narrow'),
    pytest.param(
        [1 / 8, 1 / 2, np.nan],
        -3 / 16,
        0.005,
        13 / 64,
        id='a rank of 1/8 is covered from 0.75 on, and an unranked table is left out',
    ),
    pytest.param([np.nan], np.nan, np.nan, np.nan, id='no table is ranked'),
]


@pytest.mark.parametrize(('ranks', 'center', 'width', 'pit_distance'), WORKED_RECALLS)
def test_recall_reads_the_center_the_width_and_the_pit_distance_off_the_ranks(
    ranks: list[float], center: float, width: float, pit_distance: float
) -> None:
    paired = Recall(ranks=np.array(ranks)[:, None])
    assert paired.center.item() == pytest.approx(center, nan_ok=True)
    assert paired.width.item() == pytest.approx(width, nan_ok=True)
    # BayesVet reads the ranks off a grid
    assert paired.pit_distance.item() == pytest.approx(pit_distance, abs=1e-3, nan_ok=True)


EVEN = np.linspace(0, 1, 400)  # the ranks of 400 real tables among calibrated draws
FEW = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

# the tolerance is 0.10 for both, and only a negative width can fail
JUDGED_RANKS = [
    pytest.param(EVEN, 'pass', 'pass', id='calibrated'),
    pytest.param(0.5 + EVEN / 2, 'fail', 'pass', id='the draws lie too low: center 0.25'),
    pytest.param(EVEN / 2, 'fail', 'pass', id='the draws lie too high: center -0.25'),
    pytest.param(np.round(EVEN), 'pass', 'fail', id='too narrow: every rank at an end'),
    pytest.param(0.4 + EVEN / 5, 'pass', 'pass', id='too wide: every rank near the middle'),
    pytest.param(FEW, 'undetermined', 'undetermined', id='6 tables'),
    pytest.param(np.full(6, np.nan), 'undetermined', 'undetermined', id='no table is ranked'),
]


@pytest.mark.parametrize(('ranks', 'center', 'width'), JUDGED_RANKS)
def test_the_center_and_the_width_pass_fail_or_stay_undetermined(
    ranks: np.ndarray, center: str, width: str
) -> None:
    """Every table is its own source."""
    paired = Recall(ranks=ranks[:, None])
    sources = np.arange(len(ranks))
    rng = np.random.default_rng(11)
    assert paired.judge_center(sources, rng).verdict.tolist() == [center]
    assert paired.judge_width(sources, rng).verdict.tolist() == [width]


JUDGED_SHARES = [
    pytest.param([0.45, 0.55], 'pass', id='above the floor of 0.40'),
    pytest.param([0.25, 0.35], 'fail', id='below the floor'),
    pytest.param([0.0, 0.9], 'undetermined', id='the interval holds the floor'),
    pytest.param([0.9, 1.0], 'pass', id='no gate at the top'),
]


@pytest.mark.parametrize(('per_table', 'verdict'), JUDGED_SHARES)
def test_precision_passes_fails_or_stays_undetermined_at_its_floor(
    per_table: list[float], verdict: str
) -> None:
    measured = Precision(per_table=np.tile(per_table, 10))
    judged = measured.judge(np.arange(20), np.random.default_rng(12))
    assert judged.verdict.tolist() == [verdict]


JUDGED_NEARNESSES = [
    pytest.param([0.45, 0.55], 'pass', id='below the ceiling of 0.60'),
    pytest.param([0.65, 0.75], 'fail', id='above the ceiling'),
    pytest.param([0.1, 1.0], 'undetermined', id='the interval holds the ceiling'),
    pytest.param([0.0, 0.1], 'pass', id='no gate at the bottom'),
]


@pytest.mark.parametrize(('per_table', 'verdict'), JUDGED_NEARNESSES)
def test_nearness_passes_fails_or_stays_undetermined_at_its_ceiling(
    per_table: list[float], verdict: str
) -> None:
    measured = Nearness(per_table=np.tile(per_table, 10))
    judged = measured.judge(np.arange(20), np.random.default_rng(12))
    assert judged.verdict.tolist() == [verdict]


def test_the_interval_resamples_sources_not_tables() -> None:
    """The mean of n independent uniform ranks has a standard deviation of √(1/(12n)).
    400 tables of 400 sources give n = 400. If each table has 3 siblings of the same rank
    in its source, n is 100, so the interval doubles.
    """
    ranks = np.repeat(np.linspace(0, 1, 100), 4)
    paired = Recall(ranks=ranks[:, None])
    alone = paired.judge_center(np.arange(400), np.random.default_rng(13))
    siblings = paired.judge_center(np.repeat(np.arange(100), 4), np.random.default_rng(13))
    for judged, independent in ((alone, 400), (siblings, 100)):
        half_width = 1.96 * np.sqrt(1 / 12 / independent)
        assert judged.estimate.item() == pytest.approx(0, abs=1e-9)
        assert judged.low.item() == pytest.approx(-half_width, rel=0.1)
        assert judged.high.item() == pytest.approx(half_width, rel=0.1)


def _paired_normal(rng: np.random.Generator, spread: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """2,000 real tables by 3 standard normal summaries, and 39 draws each, `spread` times as wide."""
    real = rng.standard_normal((2000, 3))  # (t, p)
    draws = spread * rng.standard_normal((2000, 39, 3))  # (t, s, p)
    return real, draws


def test_draws_from_the_real_tables_distribution_leave_5_percent_outside_at_a_mean_rank_of_half() -> (
    None
):
    """A real table is the smallest or the largest of itself and its s draws with chance 2/(s + 1),
    5 % at 39 draws.
    """
    paired = recall(*_paired_normal(np.random.default_rng(7)))
    assert paired.outside / paired.tables == pytest.approx(0.05, abs=0.02)
    assert paired.mean_rank == pytest.approx(0.5, abs=0.03)


def _distance_from_middle(ranks: np.ndarray) -> float:
    """The ranks' mean distance from 1/2, 1/4 when they are uniform."""
    return float(np.mean(np.abs(ranks - 0.5)))


def test_narrow_draws_leave_more_tables_outside_and_wide_draws_pile_the_ranks_in_the_middle() -> (
    None
):
    """Recall shows both failures: draws half as wide as the real tables leave more of them outside,
    and draws twice as wide leave fewer and rank them near 1/2.
    """
    rng = np.random.default_rng(8)
    calibrated = recall(*_paired_normal(rng))
    narrow = recall(*_paired_normal(rng, spread=0.5))
    wide = recall(*_paired_normal(rng, spread=2.0))
    assert np.all(narrow.outside > 2 * calibrated.outside)
    assert np.all(2 * wide.outside < calibrated.outside)
    assert _distance_from_middle(calibrated.ranks) == pytest.approx(0.25, abs=0.02)
    assert _distance_from_middle(wide.ranks) < 0.2


# worked by hand on one axis: a table is coded by its share of the real tables of other sources
# below it (a tie counting half), and those tables by their share among themselves.
# with 3 others coded 1/6, 1/2 and 5/6, a value between two of them codes at their midpoint
# and reaches 1/6 on 2 neighbors, and a value beyond them all codes at 0 or 1 and reaches 1/3.
# the real tables lie at 2, 5, 8 and 11, with the draws 1 and 6, 3 and 12, 5 and 9, 10 and 7
WORKED_REACHES = [
    pytest.param(
        [0, 1, 2, 3],
        [3 / 4, 1 / 4, 1 / 2, 3 / 4],
        id='own sources: the real tables reach 1/3, 1/6, 1/6, 1/3; '
        'the draws 1/3, 1/6; 1/6, 1/3; 1/6, 1/6; 1/3, 1/6',
    ),
    pytest.param(
        [0, 0, 1, 2],
        [1 / 2, 1 / 2, 1 / 2, 3 / 4],
        id='a sibling is left out: the first two tables have 2 others, coded 1/4 and 3/4, '
        'so they and their draws reach 1/2',
    ),
]


@pytest.mark.parametrize(('sources', 'expected'), WORKED_REACHES)
def test_precision_is_the_share_of_draws_within_their_real_tables_reach(
    sources: list[int], expected: list[float]
) -> None:
    """A table's reach is its mean distance to the 2 nearest real tables of other sources.
    A draw is within reach if its own is at most its real table's.
    """
    real = np.array([[2.0], [5.0], [8.0], [11.0]])
    draws = np.array([[[1.0], [6.0]], [[3.0], [12.0]], [[5.0], [9.0]], [[10.0], [7.0]]])
    measured = precision(real, draws, np.array(sources), neighbors=2)
    assert measured.per_table.tolist() == pytest.approx(expected)
    assert measured.share == pytest.approx(np.mean(expected))


def test_a_tables_precision_does_not_depend_on_the_other_tables_draws() -> None:
    """The real tables of other sources are the ruler, the same for every generator.
    Draws ten times as wide at the last table leave every other table's precision unchanged.
    """
    rng = np.random.default_rng(10)
    real = rng.standard_normal((30, 3))  # (t, p)
    draws = rng.standard_normal((30, 39, 3))  # (t, s, p)
    wider = np.concatenate([draws[:-1], 10 * draws[-1:]])
    sources = np.arange(30)
    before = precision(real, draws, sources).per_table
    after = precision(real, wider, sources).per_table
    assert np.array_equal(before[:-1], after[:-1])


def test_precision_and_nearness_read_3_neighbors() -> None:
    """The choice of #111, on the faults that the precision has to catch."""
    rng = np.random.default_rng(14)
    real = rng.standard_normal((30, 3))  # (t, p)
    draws = rng.standard_normal((30, 20, 3))  # (t, s, p)
    for measure in (precision, nearness):
        default = measure(real, draws, np.arange(30)).per_table
        assert np.array_equal(default, measure(real, draws, np.arange(30), neighbors=3).per_table)
        assert not np.array_equal(
            default, measure(real, draws, np.arange(30), neighbors=5).per_table
        )


def test_an_axis_only_one_of_two_tables_shows_costs_1_and_one_neither_shows_costs_0() -> None:
    """Worked by hand on one axis, which only the first real table shows, so both real tables
    reach 1. The first one's draw that shows the axis reaches 1 at any value (a tie, which counts
    half), and its draw that lacks the axis reaches 0. The second one's draws reach 1.
    """
    real = np.array([[3.0], [np.nan]])
    draws = np.array([[[5.0], [np.nan]], [[np.nan], [np.nan]]])
    measured = precision(real, draws, np.array([0, 1]), neighbors=1)
    assert measured.per_table.tolist() == [0.75, 0.5]


def _share_at(spread: float) -> float:
    """The precision of 39 draws per real table, `spread` times as wide as the real tables are
    around their centers: 200 tables by 4 summaries, each table its own source.
    Every spread reads the same real tables and stretches the same draws.
    """
    rng = np.random.default_rng(9)
    centers = rng.standard_normal((200, 4))  # (t, p)
    real = centers + rng.standard_normal((200, 4))
    draws = centers[:, None] + spread * rng.standard_normal((200, 39, 4))  # (t, s, p)
    return precision(real, draws, sources=np.arange(200)).share


def test_precision_is_half_for_draws_from_the_real_tables_distribution_and_falls_as_they_widen() -> (
    None
):
    """A real table and its draws are then exchangeable, so each draw is within reach with chance 1/2."""
    calibrated, wide, wider = _share_at(1.0), _share_at(2.0), _share_at(4.0)
    assert calibrated == pytest.approx(0.5, abs=0.06)
    assert calibrated - 0.1 > wide > wider


# any sample of 2 to 10 real tables by 1 to 4 summaries, missing and infinite values included
REAL_TABLES = arrays(np.float64, st.tuples(st.integers(2, 10), st.integers(1, 4)))


@given(real=REAL_TABLES)
def test_draws_that_copy_their_real_table_rank_it_at_half_on_every_measure(
    real: np.ndarray,
) -> None:
    """Every draw ties with its real table, on each axis, on the reach and on the distance to the
    nearest draws, and a tie counts half.
    """
    draws = np.repeat(real[:, None], 20, axis=1)
    ranks = recall(real, draws).ranks
    assert np.all(ranks[~np.isnan(real)] == 0.5) and np.all(np.isnan(ranks[np.isnan(real)]))
    sources = np.arange(len(real))
    assert np.all(precision(real, draws, sources, neighbors=1).per_table == 0.5)
    assert np.all(nearness(real, draws, sources, neighbors=1).per_table == 0.5)


def test_precision_refuses_a_source_that_leaves_fewer_real_tables_than_neighbors() -> None:
    """The first source holds two of the three tables, so its tables have one neighbor."""
    real = np.array([[2.0], [5.0], [8.0]])
    draws = np.repeat(real[:, None], 2, axis=1)
    with pytest.raises(ValueError, match='1 real tables of other sources'):
        precision(real, draws, np.array([0, 0, 1]), neighbors=2)


# worked by hand on one axis: with two real tables of other sources, a value codes at 0, 1/2 or 1
# below, between or above them, and at 1/4 or 3/4 on them. a real table's distance to its nearest
# draws is ranked among each draw's distance to the nearest other draws.
# the real tables lie at 2, 5 and 8, with the draws 3, 6, 9 and 8, 9, 10 and 1, 3, 2
WORKED_NEARNESSES = [
    pytest.param(
        [0, 1, 2],
        1,
        [0, 5 / 6, 1],
        id='own sources: the real tables code at 0, 1/2, 1 and lie 0, 1/4, 1/2 from a draw; '
        'the draws lie 1/2, 1/2, 1/2; 1/4, 0, 0; 1/4, 1/4, 1/4 from another',
    ),
    pytest.param(
        [0, 1, 2],
        2,
        [0, 1, 1],
        id='2 neighbors: the real tables lie 1/4, 3/8, 5/8 from two draws; '
        'the draws lie 3/4, 1/2, 3/4; 1/4, 1/8, 1/8; 3/8, 3/8, 1/4 from two others',
    ),
    pytest.param(
        [0, 0, 1],
        1,
        [1 / 3, 5 / 6, 1],
        id='a sibling is left out of the ruler: the first two tables have 1 other, at 8, '
        'so they code at 0; their draws code at 0, 0, 1 and 1/2, 1, 1',
    ),
]


@pytest.mark.parametrize(('sources', 'neighbors', 'expected'), WORKED_NEARNESSES)
def test_nearness_ranks_a_real_tables_nearest_draws_among_the_draws_own(
    sources: list[int], neighbors: int, expected: list[float]
) -> None:
    real = np.array([[2.0], [5.0], [8.0]])
    draws = np.array([[[3.0], [6.0], [9.0]], [[8.0], [9.0], [10.0]], [[1.0], [3.0], [2.0]]])
    measured = nearness(real, draws, np.array(sources), neighbors=neighbors)
    assert measured.per_table.tolist() == pytest.approx(expected)
    assert measured.share == pytest.approx(np.mean(expected))


def test_an_axis_that_a_draw_lacks_moves_it_away_and_one_the_ruler_lacks_is_left_out() -> None:
    """Worked by hand on two axes, the real tables at 0 on both. Only the first real table shows
    axis 1, so it has no ruler there.
    Of the first table's draws, all at 0 on axis 0, three show axis 1 and one lacks it.
    The one that lacks it lies 1/2 from every other draw, and the others lie 0 apart
    at any value of axis 1, like the real table.
    """
    real = np.array([[0.0, 0.0], [0.0, np.nan]])
    draws = np.zeros((2, 4, 2))
    draws[0, :, 1] = [1.0, 50.0, -50.0, np.nan]
    measured = nearness(real, draws, np.array([0, 1]), neighbors=1)
    # three ties count half, and the draw apart counts as farther
    assert measured.per_table[0] == pytest.approx(3 / 8)


def test_nearness_is_half_for_exchangeable_draws_and_rises_if_they_are_crowded() -> None:
    """200 real tables by 4 summaries, each with 80 draws from its own distribution.
    They are crowded in two ways: only the half near their center is kept, or 16 of them stand
    for five draws each. The width does not fail these clumps, since they spread like the draws.
    """
    rng = np.random.default_rng(15)
    centers = rng.standard_normal((200, 1, 4))
    real = centers[:, 0] + rng.standard_normal((200, 4))  # (t, p)
    draws = centers + rng.standard_normal((200, 80, 4))  # (t, s, p)
    from_center = np.linalg.norm(draws - centers, axis=2)  # (t, s)
    central = np.argsort(from_center, axis=1)[:, :40]
    trimmed = np.take_along_axis(draws, central[:, :, None], axis=1)
    clumped = np.repeat(draws[:, :16], 5, axis=1) + 0.1 * rng.standard_normal((200, 80, 4))
    sources = np.arange(200)
    assert nearness(real, draws, sources).share == pytest.approx(0.5, abs=0.06)
    assert nearness(real, trimmed, sources).share > 0.6
    assert nearness(real, clumped, sources).share > 0.6
    assert 'fail' not in recall(real, clumped).judge_width(sources, rng).verdict


def test_nearness_refuses_fewer_other_draws_than_neighbors() -> None:
    """Of 3 draws, each has 2 others."""
    real = np.array([[2.0], [5.0]])
    draws = np.zeros((2, 3, 1))
    with pytest.raises(ValueError, match='2 other draws'):
        nearness(real, draws, np.array([0, 1]), neighbors=3)


def _comparisons_at(a: np.ndarray, b: np.ndarray, seed: int) -> list[float]:
    """Both tests' statistics and nulls in one list, drawn from a generator of `seed`."""
    rng = np.random.default_rng(seed)
    comparisons = [c2st(a, b, rng, permutations=1), distances(a, b, rng, permutations=1)]
    values = []
    for comparison in comparisons:
        values += [*np.ravel(comparison.statistic), *np.ravel(comparison.null)]
    return values


@pytest.mark.slow
def test_one_generator_seed_gives_one_comparison() -> None:
    """Every draw comes from the generator: the shuffles, and the forest's and the folds' seeds."""
    rng = np.random.default_rng(5)
    a, b = _normal(rng), _normal(rng)
    assert _comparisons_at(a, b, seed=6) == _comparisons_at(a, b, seed=6)
