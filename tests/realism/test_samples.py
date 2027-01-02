"""The samples module's seams: c2st (against its null) and distances on two samples of
summary vectors.
"""

from __future__ import annotations

import numpy as np
import pytest
from bayesvet import agreement
from bayesvet.nulls import Comparison

from tabdgp.realism import c2st, distances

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
