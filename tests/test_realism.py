"""The realism module's seams: bias, dispersion, diversity and fidelity of real tables and their
paired draws with their verdicts, and c2st (against its null), distances and containment on two
samples of summary vectors.
"""

from __future__ import annotations

import numpy as np
import pytest
from bayesvet import agreement
from bayesvet.nulls import Comparison
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from tabdgp.realism import (
    Measure,
    c2st,
    containment,
    distances,
    judge,
    measure_bias,
    measure_dispersion,
    measure_diversity,
    measure_fidelity,
    rank_tables,
)

# worked by hand: an axis is coded as (r - 1/2)/N on the pooled ranks of its N observed values,
# ties at their average rank, a missing value at -1;
# the distance is the area between the two samples' distribution functions on the codes
WORKED_DISTANCES = [
    pytest.param([0.0, 1.0], [2.0, 3.0], 0.5, id='no overlap: codes 1/8, 3/8 vs 5/8, 7/8'),
    pytest.param(
        [1.0, 2.0], [2.0, np.nan], 7 / 12, id='a tie and a missing value: 1/6, 2/3 vs 2/3, -1'
    ),
    pytest.param([0.0], [1.0, 2.0], 0.5, id='unequal sizes: 1/6 vs 1/2, 5/6'),
]


@pytest.mark.parametrize(('a', 'b', 'expected'), WORKED_DISTANCES)
def test_a_distance_is_wasserstein_1_between_the_pooled_ranks(
    a: list[float], b: list[float], expected: float
) -> None:
    assert distances(np.array([a]).T, np.array([b]).T) == pytest.approx(expected)


def _normal(rng: np.random.Generator, shift: float = 0.0) -> np.ndarray:
    """100 datasets by 3 standard normal summaries, the second shifted by `shift`."""
    sample = rng.standard_normal((100, 3))  # (s, p)
    return sample + np.array([0.0, shift, 0.0])


def _own_sources(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A source of its own for every table of both samples."""
    sources = np.arange(len(a) + len(b))
    return sources[: len(a)], sources[len(a) :]


def _above_null(comparison: Comparison) -> bool:
    """The statistic lies above its whole null, i.e. the p-value is the smallest possible."""
    return bool(comparison.statistic > comparison.null.max())


# any sample of 1 to 20 datasets by 1 to 4 summaries, missing and infinite values included
SAMPLES = arrays(np.float64, st.tuples(st.integers(1, 20), st.integers(1, 4)))


@given(sample=SAMPLES)
def test_a_sample_lies_wholly_inside_its_own_band_from_0_to_100(sample: np.ndarray) -> None:
    """The band's ends are the sample's own smallest and largest codes,
    a missing value's -1 included.
    """
    contained = containment(sample, sample, band=(0, 100))
    assert np.all(contained.per_axis == 1) and contained.every_axis == 1


def test_containment_is_the_share_inside_the_other_band_on_each_axis_and_on_all() -> None:
    """Worked by hand at band (0, 100).
    The wide sample's missing value sits at -1, below the narrow one's band, but inside its own.
    The narrow sample lies wholly in the wide one's band, so swapping the two raises the shares.
    """
    wide = np.array([[0.0, 6.0], [1.0, 9.5], [2.0, 7.0], [np.nan, 8.0]])
    narrow = np.array([[1.0, 6.0], [2.0, 9.0]])
    wide_in_narrow = containment(wide, narrow, band=(0, 100))
    narrow_in_wide = containment(narrow, wide, band=(0, 100))
    assert wide_in_narrow.per_axis.tolist() == [0.5, 0.75] and wide_in_narrow.every_axis == 0.25
    assert narrow_in_wide.per_axis.tolist() == [1.0, 1.0] and narrow_in_wide.every_axis == 1.0


@pytest.mark.slow
def test_two_samples_of_one_distribution_score_at_chance_in_the_c2st() -> None:
    rng = np.random.default_rng(3)
    a, b = _normal(rng), _normal(rng)
    comparison = c2st(a, b, *_own_sources(a, b), rng, permutations=9)
    assert comparison.statistic == pytest.approx(0.5, abs=0.1)
    assert not _above_null(comparison)


@pytest.mark.slow
def test_a_shifted_sample_is_told_apart_above_its_whole_c2st_null() -> None:
    rng = np.random.default_rng(4)
    a, b = _normal(rng), _normal(rng, shift=1.0)
    comparison = c2st(a, b, *_own_sources(a, b), rng, permutations=4)
    assert _above_null(comparison) and comparison.p_value == 1 / 5


def _draw_sources(
    rng: np.random.Generator, sources: int, tables: int
) -> tuple[np.ndarray, np.ndarray]:
    """Several tables per source by 3 normal summaries, and each table's source.
    The tables of a source lie close together.
    """
    source_of = np.repeat(np.arange(sources), tables)  # (s,)
    centers = rng.standard_normal((sources, 3))
    return centers[source_of] + 0.2 * rng.standard_normal((len(source_of), 3)), source_of


@pytest.mark.slow
def test_the_c2st_does_not_mistake_the_sources_for_a_difference() -> None:
    """Both samples come from one distribution of sources, but no source is in both.
    A forest that trains and tests on tables of one source scores far above 0.5 here.
    """
    rng = np.random.default_rng(17)
    tables, sources = _draw_sources(rng, sources=80, tables=5)
    first = sources < 40
    comparison = c2st(tables[first], tables[~first], sources[first], sources[~first], rng, 9)
    assert comparison.statistic == pytest.approx(0.5, abs=0.15)
    assert not _above_null(comparison)


@pytest.mark.slow
def test_the_c2st_null_moves_whole_sources() -> None:
    """With 40 sources of 10 tables, few sources decide each AUC, so the null spreads widely
    (a standard deviation of about 0.10).
    A null that shuffles the tables spreads by only about 0.04 and calls chance a difference.
    """
    rng = np.random.default_rng(20)
    tables, sources = _draw_sources(rng, sources=40, tables=10)
    first = sources < 20
    comparison = c2st(tables[first], tables[~first], sources[first], sources[~first], rng, 19)
    assert comparison.null.std() > 0.06


@pytest.mark.slow
def test_the_c2st_null_keeps_both_samples_in_every_fold_with_few_sources() -> None:
    """Of 12 sources, chance often leaves one sample with too few for five folds."""
    rng = np.random.default_rng(21)
    tables, sources = _draw_sources(rng, sources=12, tables=5)
    first = sources < 6
    comparison = c2st(tables[first], tables[~first], sources[first], sources[~first], rng, 19)
    assert np.all(np.isfinite(comparison.null))


def test_the_c2st_refuses_a_sample_of_fewer_sources_than_folds() -> None:
    rng = np.random.default_rng(22)
    tables, sources = _draw_sources(rng, sources=12, tables=5)
    first = sources < 4
    with pytest.raises(ValueError, match='4 sources, fewer than the 5 folds'):
        c2st(tables[first], tables[~first], sources[first], sources[~first], rng)


@pytest.mark.slow
def test_the_c2st_scores_twins_across_the_samples_at_chance() -> None:
    """Each table of one sample has a near copy from its source in the other,
    as a real table and its draw share a schema.
    A forest that trains on one twin and tests on the other scores far below 0.5.
    """
    rng = np.random.default_rng(18)
    a = rng.standard_normal((200, 3))  # (s, p)
    b = a + 0.01 * rng.standard_normal((200, 3))
    sources = np.arange(200)
    comparison = c2st(a, b, sources, sources, rng, permutations=9)
    assert comparison.statistic == pytest.approx(0.5, abs=0.1)
    assert not _above_null(comparison)


@pytest.mark.slow
def test_the_c2st_agrees_with_bayesvet_where_no_two_tables_share_a_source() -> None:
    rng = np.random.default_rng(19)
    a, b = _normal(rng), _normal(rng, shift=1.0)
    ours = c2st(a, b, *_own_sources(a, b), rng, permutations=0).statistic
    theirs = agreement.c2st(a[None], b[None], rng).item()
    assert ours == pytest.approx(theirs, abs=0.05)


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
    ranks = rank_tables(np.array([[real]]), repeated[None, :, None])
    assert ranks.item() == pytest.approx(expected, nan_ok=True)


def test_a_real_table_is_ranked_only_if_20_of_its_draws_show_the_axis() -> None:
    """Of the 25 draws, 20 show axis 0 and 19 show axis 1."""
    draws = np.zeros((1, 25, 2))
    draws[0, 20:, 0] = np.nan
    draws[0, 19:, 1] = np.nan
    ranks = rank_tables(np.ones((1, 2)), draws)
    assert ranks[0].tolist() == pytest.approx([1.0, np.nan], nan_ok=True)


def test_bias_averages_over_the_tables_ranked_on_each_axis() -> None:
    """Worked by hand, every table's draws at 1, 2, 3, 4 on both axes.
    Axis 0 ranks 0 and 1/2, and the third table lacks it.
    Axis 1 ranks 1/8 (a tie with the lowest draw), 1 and 3/8.
    """
    real = np.array([[0.0, 1.0], [2.5, 5.0], [np.nan, 2.0]])
    # five copies of each draw, since a rank needs 20 draws
    draws = np.tile(np.array([1.0, 2.0, 3.0, 4.0])[None, :, None], (3, 5, 2))
    bias = measure_bias(rank_tables(real, draws))
    assert bias.table_count.tolist() == [2, 3]
    assert bias.mean.tolist() == pytest.approx([1 / 4, 0.0])


# worked by hand on one axis: bias is 1/2 minus the mean rank, and dispersion averages
# (covered - α) over the levels 0.50, ..., 0.99, whose mean is 0.745
WORKED_MEASURES = [
    pytest.param([0.5], 0.0, 0.255, id='in the middle: covered at every level'),
    pytest.param([0.0, 0.0], 0.5, -0.745, id='below every draw: covered at none'),
    pytest.param([0.0, 1.0], 0.0, -0.745, id='one at each end: unbiased but too narrow'),
    pytest.param(
        [1 / 8, 1 / 2, np.nan],
        3 / 16,
        0.005,
        id='a rank of 1/8 is covered from 0.75 on, and an unranked table is left out',
    ),
    pytest.param([np.nan], np.nan, np.nan, id='no table is ranked'),
]


@pytest.mark.parametrize(('ranks', 'bias', 'dispersion'), WORKED_MEASURES)
def test_bias_and_dispersion_are_read_off_the_ranks(
    ranks: list[float], bias: float, dispersion: float
) -> None:
    ranked = np.array(ranks)[:, None]
    assert measure_bias(ranked).mean.item() == pytest.approx(bias, nan_ok=True)
    assert measure_dispersion(ranked).mean.item() == pytest.approx(dispersion, nan_ok=True)


EVEN = np.linspace(0, 1, 400)  # the ranks of 400 real tables among calibrated draws
FEWER = np.linspace(0, 1, 40)

# the tolerance is 0.10 for both, and only a negative dispersion can fail
JUDGED_RANKS = [
    pytest.param(EVEN, 'pass', 'pass', id='calibrated'),
    pytest.param(np.full(40, 0.61), 'fail', 'pass', id='the draws lie too low: bias -0.11'),
    pytest.param(np.full(40, 0.39), 'fail', 'pass', id='the draws lie too high: bias 0.11'),
    pytest.param(np.round(EVEN), 'pass', 'fail', id='too narrow: every rank at an end'),
    pytest.param(0.4 + EVEN / 5, 'pass', 'pass', id='too wide: every rank near the middle'),
    pytest.param(
        0.1 + 0.9 * FEWER, 'undetermined', 'pass', id='bias has a limit within its interval'
    ),
    pytest.param(FEWER, 'pass', 'undetermined', id='dispersion has its limit within its interval'),
    pytest.param(np.zeros(30), 'fail', 'fail', id='30 tables below every draw'),
    pytest.param(np.zeros(29), 'undetermined', 'undetermined', id='29 tables: too few to judge'),
    pytest.param(np.full(6, np.nan), 'undetermined', 'undetermined', id='no table is ranked'),
]


@pytest.mark.parametrize(('ranks', 'bias', 'dispersion'), JUDGED_RANKS)
def test_bias_and_dispersion_pass_fail_or_stay_undetermined(
    ranks: np.ndarray, bias: str, dispersion: str
) -> None:
    """Every table is its own source."""
    sources = np.arange(len(ranks))
    rng = np.random.default_rng(11)
    assert measure_bias(ranks[:, None]).judge(sources, rng).verdict.tolist() == [bias]
    judged = measure_dispersion(ranks[:, None]).judge(sources, rng)
    assert judged.verdict.tolist() == [dispersion]


JUDGED_MEASURES = [
    pytest.param([-0.09, -0.09], 'pass', id='within the tolerance of 0.10'),
    pytest.param([-0.11, -0.11], 'fail', id='below the tolerance'),
    pytest.param([-0.5, 0.4], 'undetermined', id='a mean of -0.05, but the interval holds -0.10'),
    pytest.param([-0.5, 0.2], 'undetermined', id='a mean of -0.15, but the interval holds -0.10'),
    pytest.param([0.4, 0.5], 'pass', id='no gate at the top'),
]


@pytest.mark.parametrize(('per_table', 'verdict'), JUDGED_MEASURES)
def test_a_joint_measure_passes_fails_or_stays_undetermined_at_its_lower_limit(
    per_table: list[float], verdict: str
) -> None:
    measured = Measure(per_table=np.tile(per_table, 15)[:, None])
    judged = measured.judge(np.arange(30), np.random.default_rng(12))
    assert judged.verdict.tolist() == [verdict]


def test_the_interval_resamples_sources_not_tables() -> None:
    """The mean of n independent uniform ranks has a standard deviation of √(1/(12n)).
    400 tables of 400 sources give n = 400. If each table has 3 siblings of the same rank
    in its source, n is 100, so the interval doubles.
    """
    ranks = np.repeat(np.linspace(0, 1, 100), 4)
    bias = measure_bias(ranks[:, None])
    alone = bias.judge(np.arange(400), np.random.default_rng(13))
    siblings = bias.judge(np.repeat(np.arange(100), 4), np.random.default_rng(13))
    for judged, independent in ((alone, 400), (siblings, 100)):
        half_width = 1.96 * np.sqrt(1 / 12 / independent)
        assert judged.estimate.item() == pytest.approx(0, abs=1e-9)
        assert judged.interval[0] == pytest.approx([-half_width, half_width], rel=0.1)


def _paired_normal(rng: np.random.Generator, spread: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """2,000 real tables by 3 standard normal summaries, with 39 draws each, `spread` times as
    wide.
    """
    real = rng.standard_normal((2000, 3))  # (b, p)
    draws = spread * rng.standard_normal((2000, 39, 3))  # (b, s, p)
    return real, draws


def test_draws_from_the_real_tables_distribution_have_neither_bias_nor_dispersion() -> None:
    ranks = rank_tables(*_paired_normal(np.random.default_rng(7)))
    assert measure_bias(ranks).mean == pytest.approx(0, abs=0.03)
    # 39 draws leave dispersion a little below 0
    assert measure_dispersion(ranks).mean == pytest.approx(0, abs=0.04)


def test_dispersion_is_negative_for_narrow_draws_and_positive_for_wide_ones() -> None:
    """Draws half and twice as wide as the real tables, both centered on them."""
    rng = np.random.default_rng(8)
    narrow = rank_tables(*_paired_normal(rng, spread=0.5))
    wide = rank_tables(*_paired_normal(rng, spread=2.0))
    assert np.all(measure_dispersion(narrow).mean < -0.1)
    assert np.all(measure_dispersion(wide).mean > 0.1)
    for ranks in (narrow, wide):
        assert measure_bias(ranks).mean == pytest.approx(0, abs=0.03)


# worked by hand on one axis: a table is coded by its share of the real tables of other sources
# below it (a tie counting half), and those tables by their share among themselves.
# with 3 others coded 1/6, 1/2 and 5/6, a value between two of them codes at their midpoint
# and reaches 1/6 on 2 neighbors, and a value beyond them all codes at 0 or 1 and reaches 1/3.
# fidelity is the share of draws within reach, minus 1/2.
# the real tables lie at 2, 5, 8 and 11, with the draws 1 and 6, 3 and 12, 5 and 9, 10 and 7
WORKED_REACHES = [
    pytest.param(
        [0, 1, 2, 3],
        [1 / 4, -1 / 4, 0, 1 / 4],
        id='own sources: the real tables reach 1/3, 1/6, 1/6, 1/3; '
        'the draws 1/3, 1/6; 1/6, 1/3; 1/6, 1/6; 1/3, 1/6',
    ),
    pytest.param(
        [0, 0, 1, 2],
        [0, 0, 0, 1 / 4],
        id='a sibling is left out: the first two tables have 2 others, coded 1/4 and 3/4, '
        'so they and their draws reach 1/2',
    ),
]


@pytest.mark.parametrize(('sources', 'expected'), WORKED_REACHES)
def test_fidelity_is_the_share_of_draws_within_their_real_tables_reach_minus_half(
    sources: list[int], expected: list[float]
) -> None:
    """A table's reach is its mean distance to the 2 nearest real tables of other sources.
    A draw is within reach if its own is at most its real table's.
    """
    real = np.array([[2.0], [5.0], [8.0], [11.0]])
    draws = np.array([[[1.0], [6.0]], [[3.0], [12.0]], [[5.0], [9.0]], [[10.0], [7.0]]])
    measured = measure_fidelity(real, draws, np.array(sources), neighbors=2)
    assert measured.per_table[:, 0].tolist() == pytest.approx(expected)
    assert measured.mean == pytest.approx(np.mean(expected))


def test_a_tables_fidelity_does_not_depend_on_the_other_tables_draws() -> None:
    """The real tables of other sources are the ruler, the same for every generator.
    Draws ten times as wide at the last table leave every other table's fidelity unchanged.
    """
    rng = np.random.default_rng(10)
    real = rng.standard_normal((30, 3))  # (b, p)
    draws = rng.standard_normal((30, 39, 3))  # (b, s, p)
    wider = np.concatenate([draws[:-1], 10 * draws[-1:]])
    sources = np.arange(30)
    before = measure_fidelity(real, draws, sources).per_table
    after = measure_fidelity(real, wider, sources).per_table
    assert np.array_equal(before[:-1], after[:-1])


def test_diversity_and_fidelity_read_3_neighbors() -> None:
    """The choice of #111, on the faults to which fidelity has to be sensitive."""
    rng = np.random.default_rng(14)
    real = rng.standard_normal((30, 3))  # (b, p)
    draws = rng.standard_normal((30, 20, 3))  # (b, s, p)
    for measure in (measure_diversity, measure_fidelity):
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
    measured = measure_fidelity(real, draws, np.array([0, 1]), neighbors=1)
    # the shares are 3/4 and 1/2
    assert measured.per_table[:, 0].tolist() == [0.25, 0]


def test_an_axis_that_only_one_of_two_tables_shows_costs_more_than_a_rank_off_by_half() -> None:
    """Worked by hand on two axes. The first real table lies 1/2 from the other one on axis 0 and 0
    on axis 1, so 1/4 on average. Its draw lies 0 from it on axis 0, but lacks axis 1, so 1/2 on
    average. The draw is farther away, although it is closer on the only axis that both show.
    """
    real = np.array([[0.0, 0.0], [1.0, 0.0]])
    draws = np.array([[[1.0, np.nan]], [[1.0, 0.0]]])
    measured = measure_fidelity(real, draws, np.array([0, 1]), neighbors=1)
    assert measured.per_table[0].item() == -0.5


def _fidelity_at(spread: float) -> float:
    """Fidelity of 39 draws per real table, `spread` times as wide as the real tables are
    around their centers: 200 tables by 4 summaries, each table its own source.
    Every spread reads the same real tables and stretches the same draws.
    """
    rng = np.random.default_rng(9)
    centers = rng.standard_normal((200, 4))  # (b, p)
    real = centers + rng.standard_normal((200, 4))
    draws = centers[:, None] + spread * rng.standard_normal((200, 39, 4))  # (b, s, p)
    return measure_fidelity(real, draws, sources=np.arange(200)).mean.item()


def test_fidelity_is_0_for_draws_from_the_real_tables_distribution_and_falls_as_they_widen() -> (
    None
):
    """A real table and its draws are then exchangeable, so half of the draws are within reach on
    average.
    """
    calibrated, wide, wider = _fidelity_at(1.0), _fidelity_at(2.0), _fidelity_at(4.0)
    assert calibrated == pytest.approx(0, abs=0.06)
    assert calibrated - 0.1 > wide > wider


# any sample of 2 to 10 real tables by 1 to 4 summaries, missing and infinite values included
REAL_TABLES = arrays(np.float64, st.tuples(st.integers(2, 10), st.integers(1, 4)))


@given(real=REAL_TABLES)
def test_draws_that_copy_their_real_table_are_perfect_on_every_measure(
    real: np.ndarray,
) -> None:
    """Every draw ties with its real table, on each axis, on the reach and on the distance to the
    nearest draws, and a tie counts half. So every rank is 1/2, and the joint measures are 0.
    """
    draws = np.repeat(real[:, None], 20, axis=1)
    ranks = rank_tables(real, draws)
    assert np.all(ranks[~np.isnan(real)] == 0.5) and np.all(np.isnan(ranks[np.isnan(real)]))
    sources = np.arange(len(real))
    assert np.all(measure_fidelity(real, draws, sources, neighbors=1).per_table == 0)
    assert np.all(measure_diversity(real, draws, sources, neighbors=1).per_table == 0)


def test_fidelity_refuses_a_source_that_leaves_fewer_real_tables_than_neighbors() -> None:
    """The first source holds two of the three tables, so its tables have one neighbor."""
    real = np.array([[2.0], [5.0], [8.0]])
    draws = np.repeat(real[:, None], 2, axis=1)
    with pytest.raises(ValueError, match='1 real tables of other sources'):
        measure_fidelity(real, draws, np.array([0, 0, 1]), neighbors=2)


# worked by hand on one axis: with two real tables of other sources, a value codes at 0, 1/2 or 1
# below, between or above them, and at 1/4 or 3/4 on them. a real table's distance to its nearest
# draws is ranked among each draw's distance to the nearest other draws, and diversity is
# 1/2 minus this rank.
# the real tables lie at 2, 5 and 8, with the draws 3, 6, 9 and 8, 9, 10 and 1, 3, 2
WORKED_DIVERSITIES = [
    pytest.param(
        [0, 1, 2],
        1,
        [1 / 2, -1 / 3, -1 / 2],
        id='own sources: the real tables code at 0, 1/2, 1 and lie 0, 1/4, 1/2 from a draw; '
        'the draws lie 1/2, 1/2, 1/2; 1/4, 0, 0; 1/4, 1/4, 1/4 from another',
    ),
    pytest.param(
        [0, 1, 2],
        2,
        [1 / 2, -1 / 2, -1 / 2],
        id='2 neighbors: the real tables lie 1/4, 3/8, 5/8 from two draws; '
        'the draws lie 3/4, 1/2, 3/4; 1/4, 1/8, 1/8; 3/8, 3/8, 1/4 from two others',
    ),
    pytest.param(
        [0, 0, 1],
        1,
        [1 / 6, -1 / 3, -1 / 2],
        id='a sibling is left out of the ruler: the first two tables have 1 other, at 8, '
        'so they code at 0; their draws code at 0, 0, 1 and 1/2, 1, 1',
    ),
]


@pytest.mark.parametrize(('sources', 'neighbors', 'expected'), WORKED_DIVERSITIES)
def test_diversity_ranks_a_real_tables_nearest_draws_among_the_draws_own(
    sources: list[int], neighbors: int, expected: list[float]
) -> None:
    real = np.array([[2.0], [5.0], [8.0]])
    draws = np.array([[[3.0], [6.0], [9.0]], [[8.0], [9.0], [10.0]], [[1.0], [3.0], [2.0]]])
    measured = measure_diversity(real, draws, np.array(sources), neighbors=neighbors)
    assert measured.per_table[:, 0].tolist() == pytest.approx(expected)
    assert measured.mean == pytest.approx(np.mean(expected))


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
    measured = measure_diversity(real, draws, np.array([0, 1]), neighbors=1)
    # three ties count half, and the draw apart counts as farther: 1/2 - 3/8
    assert measured.per_table[0] == pytest.approx(1 / 8)


def test_diversity_is_0_for_exchangeable_draws_and_negative_if_they_are_crowded() -> None:
    """200 real tables by 4 summaries, each with 80 draws from its own distribution.
    They are crowded in two ways: only the half near their center is kept, or 16 of them stand
    for five draws each. Dispersion does not fail these clumps, since they spread like the draws.
    """
    rng = np.random.default_rng(15)
    centers = rng.standard_normal((200, 1, 4))
    real = centers[:, 0] + rng.standard_normal((200, 4))  # (b, p)
    draws = centers + rng.standard_normal((200, 80, 4))  # (b, s, p)
    from_center = np.linalg.norm(draws - centers, axis=2)  # (b, s)
    central = np.argsort(from_center, axis=1)[:, :40]
    trimmed = np.take_along_axis(draws, central[:, :, None], axis=1)
    clumped = np.repeat(draws[:, :16], 5, axis=1) + 0.1 * rng.standard_normal((200, 80, 4))
    sources = np.arange(200)
    assert measure_diversity(real, draws, sources).mean == pytest.approx(0, abs=0.06)
    assert measure_diversity(real, trimmed, sources).mean < -0.1
    assert measure_diversity(real, clumped, sources).mean < -0.1
    dispersion = measure_dispersion(rank_tables(real, clumped))
    assert 'fail' not in dispersion.judge(sources, rng).verdict


def test_diversity_refuses_fewer_other_draws_than_neighbors() -> None:
    """Of 3 draws, each has 2 others."""
    real = np.array([[2.0], [5.0]])
    draws = np.zeros((2, 3, 1))
    with pytest.raises(ValueError, match='2 other draws'):
        measure_diversity(real, draws, np.array([0, 1]), neighbors=3)


def test_diversity_refuses_real_tables_of_one_source() -> None:
    """No real table would be left to rank among, so all differences would be 0 and the draws would
    look perfect.
    """
    with pytest.raises(ValueError, match='share one source'):
        measure_diversity(np.zeros((2, 1)), np.ones((2, 5, 1)), np.array([0, 0]))


def test_only_an_axis_where_bias_fails_is_left_out_of_dispersion_and_diversity() -> None:
    """A shift of 3 SD on axis 0 also looks too narrow and crowded, so the verdicts blame bias
    alone. A shift of 0.36 SD on axis 1 puts bias at its limit of 0.10. It is undetermined there,
    so dispersion and diversity still read the axis. Fidelity reads every axis.
    """
    rng = np.random.default_rng(15)
    real = rng.standard_normal((150, 3))  # (b, p)
    draws = rng.standard_normal((150, 39, 3)) + np.array([3, 0.36, 0])  # (b, s, p)
    sources = np.arange(150)
    judged = judge(real, draws, sources, np.random.default_rng(16))
    assert judged.bias.verdict.tolist() == ['fail', 'undetermined', 'pass']
    unread = judged.dispersion.verdict == 'unread'
    assert unread.tolist() == [True, False, False]
    assert judged.dispersion.estimate[0] < -0.10
    diversity = measure_diversity(real[:, 1:], draws[:, :, 1:], sources).mean
    assert judged.diversity.estimate.tolist() == diversity.tolist()
    fidelity = measure_fidelity(real, draws, sources).mean
    assert judged.fidelity.estimate.tolist() == fidelity.tolist()


@pytest.mark.slow
def test_the_c2st_depends_on_the_generator_alone() -> None:
    """Every draw comes from the generator: the sources that change sides, and the seed of the
    forest and the folds.
    """
    rng = np.random.default_rng(5)
    a, b = _normal(rng), _normal(rng)
    first, again, other = (
        c2st(a, b, *_own_sources(a, b), np.random.default_rng(seed), permutations=1)
        for seed in (6, 6, 7)
    )
    assert (first.statistic, first.null.tolist()) == (again.statistic, again.null.tolist())
    assert first.statistic != other.statistic
