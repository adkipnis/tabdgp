"""measures.py checks on real tables alone that the realism measures catch their faults (#111).

The real tables of the fitting part are split by source: one half plays the real tables, the other
half plays the draws, so an untouched split is perfect up to chance. Known faults are then planted
in the draws' half at growing doses, on each axis's normal scores. A measure has to react to its
own faults and stay quiet on the others (FAULTS), by pass rules fixed in #111 before the run.
Crowding is planted among the tables that show the same axes, so that it cannot remove a kind of
table, which draws at their real table's schema never lack.
Two checks ask for no false alarm: a null that is perfect by construction, and the generator
against its own draws, the only place where a generated table enters.
The fidelity's distance and its number of neighbors are compared on the faults it has to catch.
measures.ipynb reads the report.
The study ran under the measures' old names and signs, which measures-setup.json still holds (#113).

pipeline:
---------
plan:
-> measures-setup.json, refused where one differs                    plan, _state_setup
bed: per split of the sources
-> the draws under each fault and dose                               plant_faults
-> each measure per axis, for all, small and large real tables       _measure_cell
-> the fidelity, each reach measured once per source                 measure_fidelity
-> the fidelity under each distance and number of neighbors          _compare_distances
-> the diversity, each distance measured once per source             measure_diversity
check:
-> the first split's fidelity and diversity against the module's,
   bitwise                                                           check
crowding: per split of the tables that show the same axes
-> the draws crowded, and crowded and widened                        select_alike, plant_crowding
-> each measure and the diversity                                    _run_crowding
null:
-> the verdicts on real tables resampled from the draws              null
draw, backup:
-> 100 datasets of the generator at each small schema, per arm       draw
-> each in turn as the real table against the other 99               backup
report:
-> every reaction and each pass rule's verdict -> measures-report.csv  report, judge_rules

Run from the repository root. Every step but `report` and `smoke` needs a clean checkout,
and refuses a setup that differs from the plan's, its commit included:

    for step in plan check bed crowding null draw backup report; do
        uv run --group registry python experiments/realism/measures.py $step
    done
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from axes import FAULTS as STRUCTURES
from axes import SETUP as AXES_SETUP
from axes import VECTORS, find_fault, read_commit
from candidates import AXES as POOL
from flat import AXES, REAL, SEED, measure_draw, measure_real_schemas
from scipy import stats

from tabdgp import Scm, realism

# =====================================================================================
# the setup, fixed in #111 before the run
# =====================================================================================

HERE = Path(__file__).parent
SETUP = HERE / 'measures-setup.json'
REPORT = HERE / 'measures-report.csv'  # a row per check, fault, dose, measure, axes and statistic
RUNS = HERE / 'measures-runs'  # the arrays of each step; ignored
WORKERS = int(os.environ.get('SLURM_CPUS_PER_TASK', '6'))  # a Slurm job's CPUs

SPLITS = 96
NULL_RUNS = 1000
BACKUP_DRAWS = 100
MOST_BACKUP_CELLS = 20_000  # rows times design columns
# apart from the seeds of flat.py and crowding.py (SEED to SEED + 4) and of the prototype
BED_SEED = SEED + 5
NULL_SEED = SEED + 6
JUDGE_SEED = SEED + 7
DRAW_SEEDS = {'default': SEED + 8, 'independent': SEED + 9}

SHARE_REACTING = 0.95  # of the splits that move in the expected direction at the largest dose
QUIET = 0.05  # the most mean change of a measure that should stay quiet
LEAST_ABSOLUTE = 0.05  # the least change of a reaction without a direction
MOST_NULL_ALARMS = 0.05  # of the runs
MOST_BACKUP_ALARMS = 5  # of the 100 runs
LEAST_BACKUP_PASSES = 95

Measure = Literal[
    'bias', 'dispersion', 'bias_small', 'bias_large', 'dispersion_small', 'dispersion_large',
    'pit_distance', 'shown', 'fidelity', 'diversity',
]  # fmt: skip
# the measures with a value per axis, in the order of the arrays
PER_AXIS: tuple[Measure, ...] = (
    'bias', 'dispersion', 'bias_small', 'bias_large', 'dispersion_small', 'dispersion_large',
    'pit_distance', 'shown',
)  # fmt: skip


@dataclass(frozen=True)
class Reaction:
    """What a fault does to one measure."""

    measure: Measure
    sign: int  # -1 falls, 1 rises, 0 moves either way by axis, so its absolute change is read


@dataclass(frozen=True)
class Fault:
    """A planted fault's doses, the measures that react and those that stay quiet
    (the diversity is quiet if it does not fall, since a rise is harmless).
    """

    doses: tuple[float, ...]
    reacts: tuple[Reaction, ...]
    quiet: tuple[Measure, ...] = ()
    grows: bool = True  # with the dose
    # a fault of some axes reacts on these alone, and the others stay quiet
    some_axes: bool = False


SHARES = (0.25, 0.5, 1.0)  # of the draws' tables
BIAS_RISES = Reaction('bias', 1)  # with draws shifted up
DISPERSION_FALLS = Reaction('dispersion', -1)
FIDELITY_FALLS = Reaction('fidelity', -1)

FAULTS: dict[str, Fault] = {
    # the draws shifted by the dose in SD
    'off_center': Fault((0.25, 0.5, 1.0), (BIAS_RISES,)),
    # this many random axes shifted by 1 SD
    'few_off_center': Fault((1, 4, 11), (BIAS_RISES,), ('bias',), grows=False, some_axes=True),
    # the draws' scores times the dose
    'too_narrow': Fault((0.8, 0.67, 0.5), (DISPERSION_FALLS,), ('bias',)),
    'too_wide': Fault(
        (1.25, 1.5, 2.0), (FIDELITY_FALLS, Reaction('dispersion', 1)), ('bias', 'diversity')
    ),
    # the axes shuffled across a share of the tables
    'wrong_combinations': Fault(SHARES, (FIDELITY_FALLS,), ('bias', 'dispersion', 'diversity')),
    # a share of the values missing
    'missing_axes': Fault(
        (0.02, 0.05, 0.1),
        (FIDELITY_FALLS, Reaction('shown', -1)),
        ('bias', 'dispersion', 'diversity'),
    ),
    # the scores times the dose, then the axes shuffled across a share of the tables (SHARES)
    'narrow_and_wrong': Fault((0.8, 0.67, 0.5), (DISPERSION_FALLS,), ('bias',)),
    # a large real table's draws shifted up by the dose in SD, a small one's down
    'opposite_shifts': Fault(
        (0.25, 0.5, 1.0),
        (Reaction('bias_large', 1), Reaction('bias_small', -1)),
        ('bias',),
    ),
}
# one structure removed from a share of the tables, by the faults of the axes' study
FAULTS |= {
    f'no_{structure}': Fault(SHARES, (Reaction('bias', 0),), ('bias',), some_axes=True)
    for structure in STRUCTURES
}
# planted among the tables that show the same axes: the share of the draws kept, those nearest to
# the other draws, and the same draws widened
KEPT = (0.75, 0.5, 0.25)
WIDENED = 1.25
DIVERSITY_FALLS = Reaction('diversity', -1)
CROWDINGS: dict[str, Fault] = {
    'crowded': Fault(KEPT, (DIVERSITY_FALLS,)),
    'crowded_wide': Fault(KEPT, (DIVERSITY_FALLS,)),
}


def _list_cells(faults: dict[str, Fault]) -> list[tuple[str, float]]:
    """Each fault at each dose, the untouched split first."""
    cells = [('untouched', 0.0)]
    cells += [(name, dose) for name, fault in faults.items() for dose in fault.doses]
    return cells


CELLS = _list_cells(FAULTS)
CROWDED_CELLS = _list_cells(CROWDINGS)
# the faults on which the test bed reads the diversity
DIVERSITY_READ = ['untouched'] + [
    name for name, fault in FAULTS.items() if 'diversity' in fault.quiet
]

# -------------------------------------------------------------------------------------
# the fidelity's distances
# -------------------------------------------------------------------------------------

Distance = Literal['ranks_among', 'ranks_pooled', 'ranks_among_blocks', 'robust']
DISTANCES: tuple[Distance, ...] = ('ranks_among', 'ranks_pooled', 'ranks_among_blocks', 'robust')
NEIGHBORS = (3, 5, 10)
CURRENT: tuple[Distance, int] = ('ranks_among', realism.NEIGHBORS)  # the module's
# the faults that the fidelity has to catch
COMPARED = ('too_wide', 'wrong_combinations', 'missing_axes')


def _name_block(axis: str) -> str:
    """An axis's block: y, or the structure that the axis reads."""
    return 'y' if axis.startswith('y_') else find_fault(POOL[axis])


BLOCKS = [_name_block(axis) for axis in AXES]
BLOCK_WEIGHTS = np.array([1 / BLOCKS.count(block) for block in BLOCKS])  # (p,)


def find_readers(structure: str) -> np.ndarray:
    """The axes that read a structure (p,)."""
    readers = np.array([find_fault(POOL[axis]) == structure for axis in AXES])
    # y's relation to a covariate is lost with the covariate's order too
    if structure == 'shuffled_covariates':
        readers[AXES.index('y_relation')] = True
    return readers


# =====================================================================================
# the real tables
# =====================================================================================


@dataclass(frozen=True)
class Tables:
    """The fitting part's real tables: t tables on p axes."""

    values: np.ndarray  # (t, p), as measured
    scores: np.ndarray  # (t, p), each axis's normal scores
    faulted: dict[str, np.ndarray]  # (t, p) per structure removed, on the scale of `scores`
    sources: np.ndarray  # (t,)
    large: np.ndarray  # (t,), more rows than the median table


# each worker process loads them once
@cache
def load_tables() -> Tables:
    """The tables and their planted structures, as the axes' study measured them."""
    listed = pd.DataFrame(json.loads(AXES_SETUP.read_text())['tables'])
    listed = listed[listed['population'] == 'flat']
    vectors = pd.read_csv(VECTORS)
    vectors = vectors[vectors['task'].isin(listed.index)].set_index(['variant', 'task'])
    whole = vectors.loc['table'].sort_index()
    values = whole[AXES].to_numpy(dtype=np.float64)
    rows = whole['rows'].to_numpy()
    faulted = {}
    for structure in STRUCTURES:
        measured = vectors.loc[f'fault_{structure}'].loc[whole.index, AXES]
        faulted[structure] = score_normally(measured.to_numpy(dtype=np.float64), values)
    return Tables(
        values=values,
        scores=score_normally(values, values),
        faulted=faulted,
        sources=listed.loc[whole.index, 'source'].to_numpy(),
        large=rows > np.median(rows),
    )


def find_alike_axes(values: np.ndarray) -> np.ndarray:
    """The axes (p,) of the most common pattern of shown axes among the tables (t, p)."""
    patterns, tables = np.unique(~np.isnan(values), axis=0, return_counts=True)
    return patterns[np.argmax(tables)]


def select_alike(tables: Tables) -> Tables:
    """The tables that show all axes of the most common pattern, on these axes alone."""
    axes = find_alike_axes(tables.values)
    rows = ~np.isnan(tables.values[:, axes]).any(axis=1)  # (t,)
    values = tables.values[rows][:, axes]
    return Tables(
        values=values,
        scores=score_normally(values, values),
        faulted={},
        sources=tables.sources[rows],
        large=tables.large[rows],
    )


def score_normally(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Each value's normal score Φ⁻¹(share of the reference below it), per axis (a tie counts
    half), the share kept half a table away from 0 and 1.
    """
    shares = _rank_among(values, reference)  # (n, p)
    tables = np.maximum(np.sum(~np.isnan(reference), axis=0), 1)  # (p,)
    return stats.norm.ppf(np.clip(shares, 0.5 / tables, 1 - 0.5 / tables))


# =====================================================================================
# the planted faults
# =====================================================================================


@dataclass(frozen=True)
class Split:
    """One half of the sources plays the real tables, the other half the draws."""

    real: np.ndarray  # (t,), indices of the tables
    draws: np.ndarray  # (d,)


def split_tables(sources: np.ndarray, index: int) -> Split:
    """The split of an index: a random half of the sources plays the real tables."""
    names = np.unique(sources)
    shuffled = np.random.default_rng([BED_SEED, index]).permutation(names)
    real = np.isin(sources, shuffled[: len(names) // 2])
    return Split(real=np.flatnonzero(real), draws=np.flatnonzero(~real))


@dataclass(frozen=True)
class Planted:
    """The draws under a fault at one dose."""

    fault: str
    dose: float
    draws: np.ndarray  # (d, p), shared by every real table
    small_draws: np.ndarray | None = None  # (d, p), a small real table's where they differ
    own: np.ndarray | None = None  # (p,), the axes a fault of some axes concerns
    kept: np.ndarray | None = None  # (d,), the rows of the draws' half that crowding leaves


def plant_faults(tables: Tables, split: Split, read: np.ndarray, index: int) -> Iterable[Planted]:
    """The draws of each cell of CELLS, in its order. The doses of one fault are nested: what a
    dose hits, every larger one hits too.
    """
    scores = tables.scores[split.draws]  # (d, p)
    yield Planted('untouched', 0.0, scores)
    for position, (name, fault) in enumerate(FAULTS.items()):
        # a generator per fault, so that a changed fault leaves the others' draws alone
        rng = np.random.default_rng([BED_SEED, index, position])
        turns = rng.random(len(scores))  # (d,), a table is hit once the dose exceeds its turn
        cell_turns = rng.random(scores.shape)  # (d, p)
        axes = rng.permutation(np.flatnonzero(read))
        for step, dose in enumerate(fault.doses):
            match name:
                case 'off_center':
                    yield Planted(name, dose, scores + dose)
                case 'few_off_center':
                    own = np.zeros(scores.shape[1], dtype=bool)
                    own[axes[: int(dose)]] = True
                    yield Planted(name, dose, scores + own, own=own)
                case 'too_narrow' | 'too_wide':
                    yield Planted(name, dose, scores * dose)
                case 'wrong_combinations':
                    yield Planted(name, dose, combine_wrongly(scores, turns < dose, rng))
                case 'missing_axes':
                    yield Planted(name, dose, np.where(cell_turns < dose, np.nan, scores))
                case 'narrow_and_wrong':
                    hit = turns < SHARES[step]
                    yield Planted(name, dose, combine_wrongly(scores * dose, hit, rng))
                case 'opposite_shifts':
                    yield Planted(name, dose, scores + dose, small_draws=scores - dose)
                case _:
                    structure = name.removeprefix('no_')
                    hit = (turns < dose)[:, None]
                    removed = np.where(hit, tables.faulted[structure][split.draws], scores)
                    yield Planted(name, dose, removed, own=find_readers(structure))


def combine_wrongly(values: np.ndarray, hit: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each axis shuffled among the tables hit (n,) that show it, so each keeps its values."""
    shuffled = values.copy()
    for axis in range(values.shape[1]):
        rows = np.flatnonzero(hit & ~np.isnan(values[:, axis]))
        shuffled[rows, axis] = values[rng.permutation(rows), axis]
    return shuffled


def plant_crowding(tables: Tables, split: Split) -> Iterable[Planted]:
    """The draws of each cell of CROWDED_CELLS, in its order."""
    scores = tables.scores[split.draws]  # (d, p)
    yield Planted('untouched', 0.0, scores, kept=np.arange(len(scores)))
    for name, widened in (('crowded', 1.0), ('crowded_wide', WIDENED)):
        for share in KEPT:
            kept = crowd(scores, tables.sources[split.draws], share)
            yield Planted(name, share, widened * scores[kept], kept=kept)


def crowd(draws: np.ndarray, sources: np.ndarray, share: float) -> np.ndarray:
    """The share of the draws with the shortest reach among the draws of other sources (kept,)."""
    distance, neighbors = CURRENT
    reaches = np.empty(len(draws))
    for source in np.unique(sources):
        own = sources == source
        apart = _measure_distances(distance, draws[own], draws[~own])
        reaches[own] = _measure_reaches(apart, neighbors)
    return np.argsort(reaches, kind='stable')[: int(share * len(draws))]


# =====================================================================================
# the measures
# =====================================================================================


def _measure_cell(tables: Tables, split: Split, planted: Planted) -> tuple[np.ndarray, float]:
    """Each measure per axis (measures, p) and the fidelity."""
    real = tables.scores[split.real]  # (t, p)
    sources = tables.sources[split.real]
    large = tables.large[split.real]
    ranks = _rank_real(real, planted.draws)  # (t, p)
    per_table = measure_fidelity(real, planted.draws, sources)  # (t,)
    shown = np.mean(~np.isnan(planted.draws), axis=0)  # (p,)
    if planted.small_draws is not None:
        small_ranks = _rank_real(real, planted.small_draws)
        ranks = np.where(large[:, None], ranks, small_ranks)
        small_per_table = measure_fidelity(real, planted.small_draws, sources)
        per_table = np.where(large, per_table, small_per_table)
    every = realism.Ranks(ranks=ranks)
    small = realism.Ranks(ranks=ranks[~large])
    big = realism.Ranks(ranks=ranks[large])
    per_axis = [
        every.bias, every.dispersion, small.bias, big.bias, small.dispersion, big.dispersion,
        every.pit_distance, shown,
    ]  # fmt: skip
    return np.stack(per_axis), realism.JointMeasure(per_table=per_table).mean


def _rank_real(real: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Each real table's ranks among the shared draws (t, p)."""
    return realism.rank_tables(real, _share_draws(real, draws)).ranks


def _share_draws(real: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """The same draws for every real table (t, d, p)."""
    return np.broadcast_to(draws, (len(real), *draws.shape))


# -------------------------------------------------------------------------------------
# the fidelity and the diversity on shared draws
# -------------------------------------------------------------------------------------


def measure_fidelity(
    real: np.ndarray, draws: np.ndarray, sources: np.ndarray, neighbors: int = CURRENT[1]
) -> np.ndarray:
    """`realism.measure_fidelity` per table (t,), on draws (d, p) that every real table shares."""
    return compare_neighbors(real, draws, sources, CURRENT[0], (neighbors,))[0]


def compare_neighbors(
    real: np.ndarray,
    draws: np.ndarray,
    sources: np.ndarray,
    distance: Distance,
    neighbors: tuple[int, ...] = NEIGHBORS,
) -> np.ndarray:
    """The fidelity per table for each number of neighbors (counts, t). The tables of a source
    share their ruler and their draws, so the draws' reaches are measured once per source.
    """
    if distance == 'ranks_pooled':
        real, draws = _rank_pooled(real, draws)
    per_table = np.empty((len(neighbors), len(real)))
    for source in np.unique(sources):
        own = np.flatnonzero(sources == source)
        together = np.concatenate([real[own], draws])  # (own + d, p)
        apart = _measure_distances(distance, together, real[sources != source])
        for index, count in enumerate(neighbors):
            shares = _rank_first(_measure_reaches(apart, count), len(own))  # (own,)
            per_table[index, own] = shares - 0.5
    return per_table


def measure_diversity(
    real: np.ndarray,
    draws: np.ndarray,
    sources: np.ndarray,
    draw_sources: np.ndarray,
    neighbors: int = CURRENT[1],
) -> np.ndarray:
    """`realism.measure_diversity` per table (t,), on draws (d, p) that every real table shares.
    These draws are real tables too, so a draw's own source (d,) is left out of its neighbors,
    like a real table's, which is not among the draws.
    """
    siblings = draw_sources[:, None] == draw_sources[None]  # (d, d), a draw itself included
    per_table = np.empty(len(real))
    for source in np.unique(sources):
        own = np.flatnonzero(sources == source)
        together = np.concatenate([real[own], draws])  # (own + d, p)
        apart = _measure_distances(CURRENT[0], together, draws, ruler=real[sources != source])
        apart[len(own) :][siblings] = np.inf
        shares = _rank_first(_measure_reaches(apart, neighbors), len(own))  # (own,)
        per_table[own] = 0.5 - shares
    return per_table


def _rank_first(reaches: np.ndarray, own: int) -> np.ndarray:
    """The rank (own,) of each of the first `own` reaches among the others, a tie counting half."""
    real_reaches = reaches[:own, None]  # (own, 1)
    draw_reaches = reaches[own:]  # (d,)
    below = np.sum(draw_reaches < real_reaches, axis=1)  # (own,)
    tied = np.sum(draw_reaches == real_reaches, axis=1)  # (own,)
    return (below + tied / 2) / len(draw_reaches)


def _measure_reaches(apart: np.ndarray, neighbors: int) -> np.ndarray:
    """Each table's mean distance to its nearest others, from the distances (n, o)."""
    return np.sort(apart, axis=1)[:, :neighbors].mean(axis=1)  # (n,)


def _measure_distances(
    distance: Distance, tables: np.ndarray, others: np.ndarray, ruler: np.ndarray | None = None
) -> np.ndarray:
    """The distance of each table to each other one (n, o), by the four candidates of #97:
    the axes' percentiles among the ruler's tables (the others by default), the same with each
    block of axes weighing alike, ranks pooled over real tables and draws, and a robust scale with
    a Euclidean distance (after Structural Coverage, arXiv 2609.06912).
    """
    ruler = others if ruler is None else ruler
    order = 1
    weights = np.ones(tables.shape[1])  # (p,)
    costs = np.ones(tables.shape[1])  # (p,), of an axis that only one of two tables shows
    match distance:
        case 'ranks_among':
            codes, other_codes = _rank_among(tables, ruler), _rank_among(others, ruler)
        case 'ranks_among_blocks':
            codes, other_codes = _rank_among(tables, ruler), _rank_among(others, ruler)
            weights = BLOCK_WEIGHTS
        case 'ranks_pooled':
            # the values are pooled ranks already
            codes, other_codes = tables, others
        case 'robust':
            codes, other_codes, costs = _scale_robustly(tables, others)
            weights = BLOCK_WEIGHTS
            order = 2
    shown, other_shown = ~np.isnan(tables), ~np.isnan(others)  # (n, p), (o, p)
    apart = np.empty((len(tables), len(others)))
    # the gaps of a few tables at a time fit in the processor's cache, which halves the run
    for first in range(0, len(tables), 4):
        few = slice(first, first + 4)
        gaps = np.abs(codes[few, None] - other_codes[None])  # (4, o, p)
        gaps = np.where(shown[few, None] != other_shown[None], costs, gaps)
        # an axis that neither table or no table of the ruler shows costs 0
        gaps[np.isnan(gaps)] = 0.0
        if order == 1 and distance != 'ranks_among_blocks':
            apart[few] = gaps.mean(axis=2)
        else:
            apart[few] = ((gaps**order) @ weights / weights.sum()) ** (1 / order)
    return apart


def _rank_among(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Each value's share of the reference's values below it, per axis (a tie counts half),
    NaN where the value is missing or the reference shows none.
    """
    ranks = np.full(values.shape, np.nan)  # (n, p)
    for axis in range(values.shape[1]):
        ordered = np.sort(reference[~np.isnan(reference[:, axis]), axis])
        if len(ordered) == 0:
            continue
        shown = ~np.isnan(values[:, axis])
        below = np.searchsorted(ordered, values[shown, axis], side='left')
        at_or_below = np.searchsorted(ordered, values[shown, axis], side='right')
        ranks[shown, axis] = (below + at_or_below) / 2 / len(ordered)
    return ranks


def _rank_pooled(real: np.ndarray, draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real tables and draws ranked among all of them, each draw counting once per real table."""
    real_tables = np.sum(~np.isnan(real), axis=0)  # (p,)
    drawn_tables = len(real) * np.sum(~np.isnan(draws), axis=0)  # (p,)
    pooled = []
    for values in (real, draws):
        # an axis that one side lacks takes its ranks from the other side
        among_real = np.nan_to_num(_rank_among(values, real)) * real_tables
        among_draws = np.nan_to_num(_rank_among(values, draws)) * drawn_tables
        ranks = (among_real + among_draws) / np.maximum(real_tables + drawn_tables, 1)
        pooled.append(np.where(np.isnan(values), np.nan, ranks))
    return pooled[0], pooled[1]


def _scale_robustly(
    tables: np.ndarray, others: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both as (x - median) / IQR of the others per axis, and the others' range on that scale,
    the cost of an axis that only one of two tables shows.
    """
    with warnings.catch_warnings():
        # an axis no other table shows leaves every statistic of it NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        # an infinite value counts as the largest finite one,
        # an IQR of 0 falls back to the sd, and an sd of 0 to 1
        largest = np.nanmax(np.where(np.isfinite(others), others, np.nan), axis=0)  # (p,)
        capped_others = np.where(np.isinf(others), largest, others)
        capped_tables = np.where(np.isinf(tables), largest, tables)
        median = np.nan_to_num(np.nanmedian(capped_others, axis=0))
        upper, lower = np.nanpercentile(capped_others, [75, 25], axis=0)
        spread = np.nanstd(capped_others, axis=0)
        scale = np.where(upper - lower > 0, upper - lower, spread)
        scale = np.where(scale > 0, scale, 1.0)
        other_codes = (capped_others - median) / scale
        extent = np.nanmax(other_codes, axis=0) - np.nanmin(other_codes, axis=0)
    return (capped_tables - median) / scale, other_codes, np.nan_to_num(extent)


# =====================================================================================
# plan: the setup -> its lock
# =====================================================================================


def plan() -> None:
    """Writes the setup, refusing to replace one that differs: a changed setup is a new study."""
    setup = _state_setup()
    if SETUP.exists() and json.loads(SETUP.read_text()) != setup:
        raise RuntimeError(f'{SETUP} holds another setup: move it aside to start a new study')
    SETUP.write_text(json.dumps(setup, indent=1) + '\n')


def _state_setup() -> dict:
    """Everything the results depend on."""
    alike = find_alike_axes(load_tables().values)
    faults = {}
    for name, fault in (FAULTS | CROWDINGS).items():
        reacts = {reaction.measure: reaction.sign for reaction in fault.reacts}
        faults[name] = {'doses': fault.doses, 'reacts': reacts, 'quiet': fault.quiet}
    setup = {
        'commit': read_commit(),
        'versions': {name: version(name) for name in ['bayesvet', 'numpy', 'scipy']},
        'data': {path.name: _hash_file(path) for path in [AXES_SETUP, VECTORS, REAL]},
        'axes': AXES,
        'splits': SPLITS,
        'support': realism.FEWEST_TABLES,
        'faults': faults,
        'crowding': {
            'axes': [axis for axis, shown in zip(AXES, alike) if shown],
            'tables': len(select_alike(load_tables()).values),
            'widened': WIDENED,
        },
        'distances': DISTANCES,
        'neighbors': NEIGHBORS,
        'gates': {
            'tolerance': realism.TOLERANCE,
            'neighbors': realism.NEIGHBORS,
            'fewest_draws': realism.FEWEST_DRAWS,
            'resamplings': realism.RESAMPLINGS,
        },
        'rules': {
            'share_reacting': SHARE_REACTING,
            'quiet': QUIET,
            'least_absolute': LEAST_ABSOLUTE,
            'most_null_alarms': MOST_NULL_ALARMS,
            'most_backup_alarms': MOST_BACKUP_ALARMS,
            'least_backup_passes': LEAST_BACKUP_PASSES,
        },
        'null_runs': NULL_RUNS,
        'backup': {'draws': BACKUP_DRAWS, 'most_cells': MOST_BACKUP_CELLS},
        'seeds': {'bed': BED_SEED, 'null': NULL_SEED, 'judge': JUDGE_SEED, 'draws': DRAW_SEEDS},
    }
    # as JSON reads it back, tuples as lists
    return json.loads(json.dumps(setup))


def _hash_file(path: Path) -> str:
    """The file's SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refuse_other_setup() -> None:
    """A step runs only the planned setup, at the planned commit."""
    if not SETUP.exists() or json.loads(SETUP.read_text()) != _state_setup():
        raise RuntimeError(f'the setup differs from {SETUP}: plan first')


# =====================================================================================
# bed and check: the test bed on real tables
# =====================================================================================


def bed(splits: int, runs: Path) -> None:
    """Every split's measures, into bed.npz."""
    _save_results(_run_split, range(splits), runs / 'bed.npz')


def _save_results(run: Callable[..., dict[str, np.ndarray]], tasks: Iterable, path: Path) -> None:
    """The arrays that `run` returns per task, stacked over the tasks."""
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run, tasks))
    arrays = {name: np.stack([result[name] for result in results]) for name in results[0]}
    np.savez_compressed(path, **arrays)


def _run_split(index: int) -> dict[str, np.ndarray]:
    """One split's measures per cell, the axes read, each cell's own axes and the distances."""
    tables = load_tables()
    split = split_tables(tables.sources, index)
    read = np.sum(~np.isnan(tables.scores[split.real]), axis=0) >= realism.FEWEST_TABLES  # (p,)
    per_axis, fidelity, diversity, own, distances = [], [], [], [], []
    for planted in plant_faults(tables, split, read, index):
        cell_per_axis, cell_fidelity = _measure_cell(tables, split, planted)
        per_axis.append(np.where(read, cell_per_axis, np.nan))
        fidelity.append(cell_fidelity)
        diversity.append(
            _average_diversity(tables, split, planted)
            if planted.fault in DIVERSITY_READ
            else np.nan
        )
        own.append(np.ones(len(AXES), dtype=bool) if planted.own is None else planted.own)
        if planted.fault in COMPARED or planted.fault == 'untouched':
            distances.append(_compare_distances(tables, split, planted, index))
    return {
        'per_axis': np.stack(per_axis),  # (cells, measures, p)
        'fidelity': np.array(fidelity),  # (cells,)
        'diversity': np.array(diversity),  # (cells,), NaN where it is not read
        'own': np.stack(own),  # (cells, p)
        'read': read,  # (p,)
        'distances': np.stack(distances),  # (compared cells, scales, distances, neighbors)
    }


def _average_diversity(tables: Tables, split: Split, planted: Planted) -> float:
    """The diversity of a cell's draws, averaged over the real tables."""
    draw_sources = tables.sources[split.draws]
    if planted.kept is not None:
        draw_sources = draw_sources[planted.kept]
    real, sources = tables.scores[split.real], tables.sources[split.real]
    return float(measure_diversity(real, planted.draws, sources, draw_sources).mean())


def _compare_distances(tables: Tables, split: Split, planted: Planted, index: int) -> np.ndarray:
    """The fidelity per scale (normal scores, values), distance and number of neighbors.
    Ranks are the same on both scales. The robust distance reads the values where the fault moves
    none of them, and the normal scores where the fault stretches them.
    """
    sources = tables.sources[split.real]
    fidelity = np.full((2, len(DISTANCES), len(NEIGHBORS)), np.nan)
    for position, distance in enumerate(DISTANCES):
        real = tables.scores[split.real]
        if distance != 'robust' or planted.fault in ('untouched', 'too_wide'):
            per_table = compare_neighbors(real, planted.draws, sources, distance)
            fidelity[0, position] = per_table.mean(axis=1)
        if distance == 'robust' and planted.fault != 'too_wide':
            draws = _restore_values(tables, planted.draws)
            per_table = compare_neighbors(tables.values[split.real], draws, sources, distance)
            fidelity[1, position] = per_table.mean(axis=1)
    return fidelity


def _restore_values(tables: Tables, scores: np.ndarray) -> np.ndarray:
    """The measured values behind normal scores that a fault has moved between tables or dropped."""
    values = np.full(scores.shape, np.nan)
    for axis in range(scores.shape[1]):
        shown = ~np.isnan(tables.scores[:, axis])
        # tied values share one score, so any of them restores it
        known, first = np.unique(tables.scores[shown, axis], return_index=True)
        kept = ~np.isnan(scores[:, axis])
        found = np.searchsorted(known, scores[kept, axis])
        values[kept, axis] = tables.values[shown, axis][first][found]
    return values


def check(cells: int | None = None) -> None:
    """Refuses a fidelity or a diversity on the first split that differs from the module's in any
    bit.
    """
    positions = range(len(CELLS))[:cells]
    with ProcessPoolExecutor(WORKERS) as pool:
        differing = [cell for cell in pool.map(_check_cell, positions) if cell is not None]
    if differing:
        raise RuntimeError(f'the shared draws give another fidelity or diversity at {differing}')
    print(f'{len(positions)} cells agree with the module to the bit')


def _check_cell(position: int) -> tuple[str, float] | None:
    """The cell, if its fidelity or its diversity per table differs."""
    tables = load_tables()
    split = split_tables(tables.sources, 0)
    read = np.sum(~np.isnan(tables.scores[split.real]), axis=0) >= realism.FEWEST_TABLES  # (p,)
    planted = list(plant_faults(tables, split, read, 0))[position]
    real, sources = tables.scores[split.real], tables.sources[split.real]
    for draws in (planted.draws, planted.small_draws):
        if draws is None:
            continue
        measured = realism.measure_fidelity(real, _share_draws(real, draws), sources).per_table
        if not np.array_equal(measured, measure_fidelity(real, draws, sources)):
            return CELLS[position]
    if planted.fault in DIVERSITY_READ:
        shared = _share_draws(real, planted.draws)
        measured = realism.measure_diversity(real, shared, sources).per_table
        # the module takes every draw as its own source
        alone = np.arange(len(planted.draws))
        if not np.array_equal(measured, measure_diversity(real, planted.draws, sources, alone)):
            return CELLS[position]
    return None


# =====================================================================================
# crowding: the test bed among the tables that show the same axes
# =====================================================================================


def crowding(splits: int, runs: Path) -> None:
    """Every split's measures under crowding, into crowding.npz."""
    _save_results(_run_crowding, range(splits), runs / 'crowding.npz')


def _run_crowding(index: int) -> dict[str, np.ndarray]:
    """One split's measures per cell of CROWDED_CELLS."""
    tables = select_alike(load_tables())
    split = split_tables(tables.sources, index)
    per_axis, fidelity, diversity = [], [], []
    for planted in plant_crowding(tables, split):
        cell_per_axis, cell_fidelity = _measure_cell(tables, split, planted)
        per_axis.append(cell_per_axis)
        fidelity.append(cell_fidelity)
        diversity.append(_average_diversity(tables, split, planted))
    return {
        'per_axis': np.stack(per_axis),  # (cells, measures, p)
        'fidelity': np.array(fidelity),  # (cells,)
        'diversity': np.array(diversity),  # (cells,)
    }


# =====================================================================================
# null: real tables resampled from the draws
# =====================================================================================


def null(runs_of_null: int, runs: Path) -> None:
    """The verdicts where every table plays a draw and resampled sources play the real tables,
    into null.npz.
    """
    with ProcessPoolExecutor(WORKERS) as pool:
        verdicts = list(pool.map(_run_null, range(runs_of_null), chunksize=10))
    np.savez_compressed(runs / 'null.npz', verdicts=np.stack(verdicts))  # (runs, 2, p)


def _run_null(index: int) -> np.ndarray:
    """One run's verdicts on the bias and the dispersion (2, p)."""
    ranks, sources = _rank_population()
    rng = np.random.default_rng([NULL_SEED, index])
    names = np.unique(sources)
    # a source drawn twice counts as two sources
    drawn = rng.choice(names, size=len(names))
    rows = [np.flatnonzero(sources == name) for name in drawn]
    labels = np.repeat(np.arange(len(drawn)), [len(own) for own in rows])
    paired = realism.Ranks(ranks=ranks[np.concatenate(rows)])
    return _judge_ranks(paired, labels, rng)


@cache
def _rank_population() -> tuple[np.ndarray, np.ndarray]:
    """Each table's ranks among all tables, and the sources."""
    tables = load_tables()
    return _rank_real(tables.scores, tables.scores), tables.sources


def _judge_ranks(
    paired: realism.Ranks, sources: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """The verdicts on the bias and the dispersion (2, p), '' on an axis that is not read."""
    verdicts = [
        paired.judge_bias(sources, rng).verdict,
        paired.judge_dispersion(sources, rng).verdict,
    ]
    return np.where(paired.tables >= realism.FEWEST_TABLES, np.stack(verdicts), '')


# =====================================================================================
# draw and backup: the generator against its own draws
# =====================================================================================


def draw(schemas: int | None, runs: Path) -> None:
    """BACKUP_DRAWS datasets of each arm at each small schema of the fitting part, measured."""
    listed = _list_schemas()[:schemas]
    for arm, overrides in (('default', {}), ('independent', {'dependence': 'none'})):
        tasks = [
            (row['position'], json.loads(row['schema']) | overrides, DRAW_SEEDS[arm])
            for row in listed.to_dict('records')
        ]
        with ProcessPoolExecutor(WORKERS) as pool:
            vectors = list(pool.map(_draw_schema, tasks, chunksize=4))
        np.save(runs / f'backup-{arm}.npy', np.stack(vectors))  # (t, s, p)


def _list_schemas() -> pd.DataFrame:
    """The fitting part's tables of at most MOST_BACKUP_CELLS cells."""
    real = pd.read_csv(REAL)
    sizes = measure_real_schemas(real)
    small = sizes['rows'] * sizes['design_columns'] <= MOST_BACKUP_CELLS
    return real[(real['part'] == 'fitting') & small].sort_values('position')


def _draw_schema(task: tuple[int, dict, int]) -> np.ndarray:
    """One schema's draws (s, p)."""
    position, overrides, seed = task
    scm = Scm.flat(**overrides)
    keys = range(position * BACKUP_DRAWS, (position + 1) * BACKUP_DRAWS)
    return np.stack([measure_draw(scm, seed, key) for key in keys])


def backup(runs_of_backup: int, runs: Path) -> None:
    """The verdicts where each draw in turn plays the real table against the 99 others of the
    defaults, or against 99 under `dependence='none'`, into backup.npz.
    """
    tasks = [(index, runs) for index in range(runs_of_backup)]
    _save_results(_run_backup, tasks, runs / 'backup.npz')


def _run_backup(task: tuple[int, Path]) -> dict[str, np.ndarray]:
    """One run's verdicts, its fidelity and its diversity."""
    index, runs = task
    default = np.load(runs / 'backup-default.npy')  # (t, s, p)
    independent = np.load(runs / 'backup-independent.npy')  # (t, s, p)
    sources = _list_schemas()['source'].to_numpy()[: len(default)]
    rng = np.random.default_rng([JUDGE_SEED, index])
    real = default[:, index]  # (t, p)
    others = np.delete(default, index, axis=1)  # (t, s - 1, p)
    faulted = np.delete(independent, index, axis=1)  # (t, s - 1, p)
    fidelity = realism.measure_fidelity(real, others, sources).judge(sources, rng)
    default_verdicts = _judge_ranks(realism.rank_tables(real, others), sources, rng)
    independent_verdicts = _judge_ranks(realism.rank_tables(real, faulted), sources, rng)
    # a shifted axis lowers the diversity too
    unbiased = default_verdicts[0] != 'fail'  # (p,)
    measured = realism.measure_diversity(real[:, unbiased], others[:, :, unbiased], sources)
    diversity = measured.judge(sources, rng)
    return {
        'default': default_verdicts,
        'independent': independent_verdicts,
        'fidelity': np.array([fidelity.estimate[0], fidelity.low[0], fidelity.high[0]]),
        'fidelity_verdict': fidelity.verdict,
        'diversity': np.array([diversity.estimate[0], diversity.low[0], diversity.high[0]]),
        'diversity_verdict': diversity.verdict,
    }


# =====================================================================================
# report: the arrays -> the pass rules' verdicts
# =====================================================================================

COLUMNS = ['check', 'fault', 'dose', 'measure', 'axes', 'statistic', 'value']


def report(runs: Path, path: Path) -> None:
    """Every reaction, each rule's verdict (1 passes, 0 fails) and the distances."""
    arrays = dict(np.load(runs / 'bed.npz'))
    records = judge_rules(arrays) + _report_axes(arrays) + report_distances(arrays['distances'])
    crowded = dict(np.load(runs / 'crowding.npz'))
    records += judge_crowding(crowded) + _report_crowding(crowded)
    records += _report_null(np.load(runs / 'null.npz')['verdicts'])
    records += _report_backup(dict(np.load(runs / 'backup.npz')))
    pd.DataFrame(records, columns=COLUMNS).to_csv(path, index=False, float_format='%.6g')


def _record(
    check: str, fault: str, dose: float, measure: str, axes: str
) -> Callable[[str, float], dict]:
    """A function that records one statistic of this cell."""
    cell = {'check': check, 'fault': fault, 'dose': dose, 'measure': measure, 'axes': axes}
    return lambda statistic, value: cell | {'statistic': statistic, 'value': float(value)}


# -------------------------------------------------------------------------------------
# the pass rules on the test bed
# -------------------------------------------------------------------------------------


def judge_rules(arrays: dict[str, np.ndarray]) -> list[dict]:
    """Rules 1 to 4: untouched, dose, largest dose and quiet."""
    return _judge_untouched(arrays) + _judge_faults(arrays, FAULTS, CELLS)


def judge_crowding(arrays: dict[str, np.ndarray]) -> list[dict]:
    """Rules 2 and 3 on the diversity of crowded draws."""
    return _judge_faults(arrays, CROWDINGS, CROWDED_CELLS)


def _judge_faults(
    arrays: dict[str, np.ndarray], faults: dict[str, Fault], every_cell: list[tuple[str, float]]
) -> list[dict]:
    """Each fault's reactions and the measures that should stay quiet."""
    records = []
    for name, fault in faults.items():
        cells = [every_cell.index((name, dose)) for dose in fault.doses]
        for reaction in fault.reacts:
            records += _judge_reaction(arrays, name, fault, cells, reaction)
        for measure in fault.quiet:
            changes = _average_changes(
                arrays, cells, measure, 'other' if fault.some_axes else 'all'
            )
            for dose, change in zip(fault.doses, _average(changes, axis=0)):
                record = _record('quiet', name, dose, measure, 'quiet')
                # a rise of the diversity is harmless
                moved = -change if measure == 'diversity' else abs(change)
                records += [record('change', change), record('passes', moved < QUIET)]
    return records


def _judge_untouched(arrays: dict[str, np.ndarray]) -> list[dict]:
    """The untouched split lies within one SD over the splits of 0."""
    records = []
    for measure in ('bias', 'dispersion', 'fidelity'):
        if measure == 'fidelity':
            values = arrays['fidelity'][:, 0]  # (splits,)
        else:
            per_axis = arrays['per_axis'][:, 0, PER_AXIS.index(measure)]  # (splits, p)
            values = np.nanmean(per_axis, axis=1)  # (splits,)
        mean, spread = values.mean(), values.std(ddof=1)
        record = _record('untouched', 'untouched', 0.0, measure, 'all')
        records += [
            record('mean', mean),
            record('sd', spread),
            record('passes', abs(mean) <= spread),
        ]
    return records


def _judge_reaction(
    arrays: dict[str, np.ndarray], name: str, fault: Fault, cells: list[int], reaction: Reaction
) -> list[dict]:
    """The mean reaction grows with every dose, and nearly every split reacts at the largest."""
    axes = 'own' if fault.some_axes else 'all'
    changes = _average_changes(arrays, cells, reaction.measure, axes, reaction.sign == 0)
    # a split that reads none of the fault's axes has no reaction
    changes = changes[~np.isnan(changes).any(axis=1)]  # (splits, doses)
    # a fall counts as a positive reaction where the measure should fall
    reactions = changes * (reaction.sign or 1)
    means = reactions.mean(axis=0)  # (doses,)
    records = []
    for step, dose in enumerate(fault.doses):
        record = _record('reaction', name, dose, reaction.measure, axes)
        records += [
            record('change', changes[:, step].mean()),
            record('sd', changes[:, step].std(ddof=1)),
            record('splits', len(changes)),
        ]
    if fault.grows:
        grows = bool(np.all(np.diff(means, prepend=0.0) > 0))
        records += [_record('dose', name, fault.doses[-1], reaction.measure, axes)('passes', grows)]
    least = LEAST_ABSOLUTE if reaction.sign == 0 else 0.0
    largest = reactions[:, -1]
    reacting = largest >= least if reaction.sign == 0 else largest > least
    record = _record('largest', name, fault.doses[-1], reaction.measure, axes)
    records += [
        record('share', reacting.mean()),
        record('passes', reacting.mean() >= SHARE_REACTING),
    ]
    return records


def _average_changes(
    arrays: dict[str, np.ndarray], cells: list[int], measure: str, axes: str, absolute: bool = False
) -> np.ndarray:
    """The change against the same split untouched, averaged over the axes (splits, doses)."""
    if measure in ('fidelity', 'diversity'):
        return arrays[measure][:, cells] - arrays[measure][:, :1]
    changes = _measure_changes(arrays, cells, measure)  # (splits, doses, p)
    if axes == 'own':
        changes = np.where(arrays['own'][:, cells], changes, np.nan)
    elif axes == 'other':
        changes = np.where(arrays['own'][:, cells], np.nan, changes)
    if absolute:
        changes = np.abs(changes)
    return _average(changes, axis=2)


def _measure_changes(arrays: dict[str, np.ndarray], cells: list[int], measure: str) -> np.ndarray:
    """Each axis's change against the same split untouched (splits, doses, p)."""
    values = arrays['per_axis'][:, :, PER_AXIS.index(measure)]  # (splits, cells, p)
    return values[:, cells] - values[:, :1]


def _average(values: np.ndarray, axis: int) -> np.ndarray:
    """The mean over the values shown, NaN where none is."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(values, axis=axis)


def _report_axes(arrays: dict[str, np.ndarray]) -> list[dict]:
    """Each axis's mean over the splits, and every cell's mean over the axes."""
    records = []
    means = _average(arrays['per_axis'], axis=0)  # (cells, measures, p)
    for cell, (fault, dose) in enumerate(CELLS):
        for position, measure in enumerate(PER_AXIS):
            overall = _average(means[cell, position], axis=0)
            records += [_record('level', fault, dose, measure, 'all')('mean', overall)]
            for axis, value in zip(AXES, means[cell, position]):
                records += [_record('axis', fault, dose, measure, axis)('mean', value)]
        fidelity = arrays['fidelity'][:, cell].mean()
        records += [_record('level', fault, dose, 'fidelity', 'all')('mean', fidelity)]
        if fault in DIVERSITY_READ:
            diversity = arrays['diversity'][:, cell].mean()
            records += [_record('level', fault, dose, 'diversity', 'all')('mean', diversity)]
    for axis, share in zip(AXES, arrays['read'].mean(axis=0)):
        records += [_record('axis', 'untouched', 0.0, 'read', axis)('share', share)]
    return records


def _report_crowding(arrays: dict[str, np.ndarray]) -> list[dict]:
    """Each measure's level under crowding, and its change against the same split untouched."""
    records = []
    for measure in ('bias', 'dispersion', 'diversity', 'fidelity'):
        levels = arrays.get(measure)  # (splits, cells)
        if levels is None:
            levels = _average(arrays['per_axis'][:, :, PER_AXIS.index(measure)], axis=2)
        changes = levels - levels[:, :1]
        for cell, (fault, dose) in enumerate(CROWDED_CELLS):
            record = _record('crowding', fault, dose, measure, 'alike')
            records += [
                record('mean', levels[:, cell].mean()),
                record('change', changes[:, cell].mean()),
                record('sd', changes[:, cell].std(ddof=1)),
            ]
    return records


# -------------------------------------------------------------------------------------
# the fidelity's distances
# -------------------------------------------------------------------------------------


def report_distances(distances: np.ndarray) -> list[dict]:
    """Per distance and number of neighbors, the mean change per SD over the splits at the largest
    dose of each fault that the fidelity has to catch, and whether it beats the current one on all.
    """
    cells = [cell for cell in CELLS if cell[0] == 'untouched' or cell[0] in COMPARED]
    sharpness = {}
    records = []
    for position, distance in enumerate(DISTANCES):
        for index, count in enumerate(NEIGHBORS):
            per_fault = []
            for fault in COMPARED:
                scale = 1 if distance == 'robust' and fault != 'too_wide' else 0
                largest = cells.index((fault, FAULTS[fault].doses[-1]))
                fidelity = distances[:, :, scale, position, index]  # (splits, cells)
                falls = fidelity[:, 0] - fidelity[:, largest]  # (splits,)
                per_fault += [falls.mean() / falls.std(ddof=1)]
                record = _record('distance', fault, cells[largest][1], f'{distance}_{count}', 'all')
                records += [record('change', -falls.mean()), record('fall_per_sd', per_fault[-1])]
            sharpness[distance, count] = np.array(per_fault)
    for (distance, count), per_fault in sharpness.items():
        beats = bool(np.all(per_fault > sharpness[CURRENT]))
        record = _record('distance', 'every', 0.0, f'{distance}_{count}', 'all')
        records += [record('beats_current', beats)]
    return records


# -------------------------------------------------------------------------------------
# the checks for false alarms
# -------------------------------------------------------------------------------------


def _count_verdicts(verdicts: np.ndarray, check: str, fault: str) -> list[dict]:
    """The share of runs (runs, 2, p) with a failing axis, and the mean axes per verdict."""
    records = []
    for position, measure in enumerate(['bias', 'dispersion']):
        judged = verdicts[:, position]  # (runs, p)
        record = _record(check, fault, 0.0, measure, 'all')
        records += [record('runs_failing', np.any(judged == 'fail', axis=1).mean())]
        for verdict in ('pass', 'fail', 'undetermined'):
            records += [record(f'axes_{verdict}', np.sum(judged == verdict, axis=1).mean())]
    return records


def _report_null(verdicts: np.ndarray) -> list[dict]:
    """Rule 5: any axis fails in at most 5 % of the runs."""
    records = _count_verdicts(verdicts, 'perfect', 'untouched')
    for position, measure in enumerate(['bias', 'dispersion']):
        alarms = np.any(verdicts[:, position] == 'fail', axis=1).mean()
        record = _record('perfect', 'untouched', 0.0, measure, 'all')
        records += [record('passes', alarms <= MOST_NULL_ALARMS)]
    return records


def _report_backup(arrays: dict[str, np.ndarray]) -> list[dict]:
    """The generator passes against its own draws, and fails without relations."""
    records = _count_verdicts(arrays['default'], 'backup', 'untouched')
    records += _count_verdicts(arrays['independent'], 'backup', 'independent')
    for position, measure in enumerate(['bias', 'dispersion']):
        alarms = np.any(arrays['default'][:, position] == 'fail', axis=1).sum()
        record = _record('backup', 'untouched', 0.0, measure, 'all')
        records += [record('passes', alarms <= MOST_BACKUP_ALARMS)]
    passing = np.sum(arrays['fidelity_verdict'] == 'pass')
    record = _record('backup', 'untouched', 0.0, 'fidelity', 'all')
    records += [
        record('mean', arrays['fidelity'][:, 0].mean()),
        record('runs_passing', passing),
        record('passes', passing >= LEAST_BACKUP_PASSES),
    ]
    records += report_backup_diversity(arrays['diversity'][:, 0], arrays['diversity_verdict'][:, 0])
    relations = np.array([find_fault(POOL[axis]) == 'shuffled_covariates' for axis in AXES])
    caught = np.any(arrays['independent'][:, 0, relations] == 'fail', axis=1).sum()
    record = _record('backup', 'independent', 0.0, 'bias', 'relations')
    records += [
        record('runs_failing', caught),
        record('passes', caught >= LEAST_BACKUP_PASSES),
    ]
    return records


def report_backup_diversity(estimates: np.ndarray, verdicts: np.ndarray) -> list[dict]:
    """The diversity (runs,) passes in nearly every run, and its mean lies within one SD of 0."""
    passing = np.sum(verdicts == 'pass')
    record = _record('backup', 'untouched', 0.0, 'diversity', 'all')
    records = [record('runs_passing', passing), record('passes', passing >= LEAST_BACKUP_PASSES)]
    mean, spread = estimates.mean(), estimates.std(ddof=1)
    record = _record('perfect_value', 'untouched', 0.0, 'diversity', 'all')
    records += [
        record('mean', mean),
        record('sd', spread),
        record('passes', abs(mean) <= spread),
    ]
    return records


# =====================================================================================
# main
# =====================================================================================


def smoke(runs: Path) -> None:
    """Every step on a few splits, runs and schemas, without the lock and without a score."""
    runs.mkdir(parents=True, exist_ok=True)
    check(cells=6)
    bed(2, runs)
    crowding(2, runs)
    null(20, runs)
    draw(60, runs)
    backup(4, runs)
    report(runs, runs / 'report.csv')
    written = pd.read_csv(runs / 'report.csv')
    print(f'{len(written)} rows, checks: {", ".join(written["check"].unique())}')


if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('step', choices=['plan', 'check', 'bed', 'crowding', 'null', 'draw', 'backup', 'report', 'smoke'])
    parser.add_argument('--smoke-runs', type=Path, help="the smoke run's directory")
    arguments = parser.parse_args()
    # fmt: on
    if arguments.step not in ('plan', 'report', 'smoke'):
        _refuse_other_setup()
        RUNS.mkdir(exist_ok=True)
    match arguments.step:
        case 'plan':
            plan()
        case 'check':
            check()
        case 'bed':
            bed(SPLITS, RUNS)
        case 'crowding':
            crowding(SPLITS, RUNS)
        case 'null':
            null(NULL_RUNS, RUNS)
        case 'draw':
            draw(None, RUNS)
        case 'backup':
            backup(BACKUP_DRAWS, RUNS)
        case 'report':
            report(RUNS, REPORT)
        case 'smoke':
            smoke(arguments.smoke_runs)
