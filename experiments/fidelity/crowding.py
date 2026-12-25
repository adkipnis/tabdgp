"""crowding.py asks whether precision needs a gate at its top, on draws crowded at known doses (#102).

A real table's precision is its rank on the reach among its 39 draws,
and a table at the top reaches farther than every one of its draws.
A generator that crowds its draws into the dense part of the real tables puts the real tables
of the sparse parts at the top, while it passes the floor and, as long as each axis's range
stays covered, recall. A gate at the top would count these tables.
The arms, each read on the certifying part's tables inside the default sizes:

- `default`, `independent` and `tabicl`: flat.py's committed draws.
- `shuffle`: the defaults' draws sorted on every axis, so that they rise and fall together,
  which leaves recall unchanged.
- `dial`: 2,000 draws of the defaults per real table, of which 39 are picked with weight
  exp(−γ × reach), the reach measured to the fitting part's tables. A γ above 0 crowds,
  one below 0 widens.
- `control`: a table of the defaults in each real table's place, the slow test's and
  REPLICATES more.

The odd one out (a real table's mean distance to its draws, ranked among the 40) is reported
beside the precision.

pipeline:
---------
the certifying tables inside the default sizes, and the committed draws per arm (flat.py)
-> the defaults' draws sorted per axis                              _shuffle_draws
-> per real table, 2,000 draws, their reaches to the fitting
   part's tables, 39 picked per dose                                _dial_table, _pick_draws
-> per real table, the stand-ins                                    _draw_stand_ins
-> per arm and dose: recall, the precision, its tables at the top,
   the odd one out                                                  _report_draws, _rank_odd_one_out
-> crowding-report.csv

Run from the repository root, in about 20 minutes on a laptop:

    uv run python experiments/fidelity/crowding.py
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
from flat import AXES, DRAWS, REAL, SEED, gate_recall, measure_draw, pair_draws, path_draws
from scipy.stats import binom

from tabdgp import Scm, fidelity

# =====================================================================================
# the files, the arms and the doses
# =====================================================================================

HERE = Path(__file__).parent
REPORT = HERE / 'crowding-report.csv'  # a row per statistic, arm, dose, replicate and axis
COLUMNS = ['statistic', 'arm', 'dose', 'replicate', 'axis', 'value']
CANDIDATES = 2000  # draws of the defaults per real table, of which the dial picks DRAWS
DOSES = [-200, -100, 0, 25, 50, 100, 200, 400, 800]  # of γ, fixed before the run
CHUNK = 250  # candidates whose reaches are measured at once, so that their gaps fit in memory
REPLICATES = 100  # sets of stand-ins beside the slow test's
# apart from the paired draws' (SEED), the drawn schemas' (SEED + 1)
# and the slow test's stand-ins' (SEED + 2)
DIAL_SEED = SEED + 3
REPLICATE_SEED = SEED + 4

Arm = Literal['default', 'independent', 'tabicl', 'shuffle', 'dial', 'control']
ARMS: tuple[Arm, ...] = get_args(Arm)
COMMITTED: tuple[Arm, ...] = ('default', 'independent', 'tabicl')

# =====================================================================================
# the arms against the certifying tables
# =====================================================================================


def compare(arms: list[Arm]) -> list[dict]:
    """Every statistic of the arms on the certifying part's tables inside the default sizes."""
    real = pd.read_csv(REAL)
    inside = real[real['stratum'] == 'inside']
    tables = inside[inside['part'] == 'certifying']
    real_vectors = tables[AXES].to_numpy()  # (t, p)
    sources = tables['source'].to_numpy()  # (t,)
    committed = {}
    for arm in COMMITTED:
        committed[arm] = pair_draws(pd.read_csv(path_draws(arm, 'inside')), tables)  # (t, s, p)
    # the axes the defaults fail are the named gaps, as long as the slow tests pass
    named_gaps = _fail_recall(fidelity.recall(real_vectors, committed['default']))
    # a calibrated generator puts each real table at the top with chance 1 / (DRAWS + 1)
    top_gate = binom.ppf(0.99, len(tables), 1 / (DRAWS + 1))
    records = [_record('top_gate', {}, top_gate)]

    for arm in arms:
        cell = {'arm': arm}
        match arm:
            case 'default' | 'independent' | 'tabicl':
                draws = committed[arm]
                records += _report_draws(cell, real_vectors, draws, sources, named_gaps)
            case 'shuffle':
                draws = _shuffle_draws(committed['default'])
                records += _report_draws(cell, real_vectors, draws, sources, named_gaps)
            case 'dial':
                fitting = inside[inside['part'] == 'fitting'][AXES].to_numpy()  # (others, p)
                picked = _dial_tables(tables, fitting)  # (doses, t, s, p)
                for dose, draws in zip(DOSES, picked):
                    cell = {'arm': arm, 'dose': dose}
                    records += _report_draws(cell, real_vectors, draws, sources, named_gaps)
            case 'control':
                stand_ins, replicates = _draw_stand_ins(tables)  # (t, p), (REPLICATES, t, p)
                draws = committed['default']
                records += _report_draws(cell, stand_ins, draws, sources, named_gaps)
                for replicate, replicate_ins in enumerate(replicates):
                    cell = {'arm': arm, 'replicate': replicate}
                    precision = fidelity.precision(replicate_ins, draws, sources)
                    records += _record_precision(cell, precision)
    return records


# -------------------------------------------------------------------------------------
# the shuffle
# -------------------------------------------------------------------------------------


def _shuffle_draws(draws: np.ndarray) -> np.ndarray:
    """Each table's draws sorted on every axis, so that a draw low on one axis is low on all.
    Every draw of a table shows the same axes (its schema fixes them), so no gap moves.
    """
    return np.sort(draws, axis=1)  # (t, s, p)


# -------------------------------------------------------------------------------------
# the dial: candidates -> their reaches -> the picks per dose
# -------------------------------------------------------------------------------------


def _dial_tables(tables: pd.DataFrame, fitting: np.ndarray) -> np.ndarray:
    """The DRAWS picked per dose and real table, a process per table at a time."""
    tasks = []
    for table in tables.to_dict('records'):
        tasks.append((table['position'], json.loads(table['schema']), fitting))
    with ProcessPoolExecutor() as pool:
        picked = list(pool.map(_dial_table, tasks))  # t × (doses, s, p)
    return np.stack(picked, axis=1)  # (doses, t, s, p)


def _dial_table(task: tuple[int, dict, np.ndarray]) -> np.ndarray:
    """CANDIDATES draws of the defaults at a real table's schema and the DRAWS picked per dose."""
    position, schema, fitting = task
    scm = Scm.flat(**schema)
    candidates = []
    for draw in range(CANDIDATES):
        candidates.append(measure_draw(scm, DIAL_SEED, position * CANDIDATES + draw))
    candidates = np.stack(candidates)  # (CANDIDATES, p)
    reaches = []
    for start in range(0, CANDIDATES, CHUNK):
        chunk = candidates[start : start + CHUNK]  # (CHUNK, p)
        reaches.append(fidelity._measure_reach(chunk, fitting, neighbors=5))
    reach = np.concatenate(reaches)  # (CANDIDATES,)
    noise = np.random.default_rng([DIAL_SEED, position]).gumbel(size=CANDIDATES)
    picked = []
    for dose in DOSES:
        picked.append(candidates[_pick_draws(reach, noise, dose)])  # (s, p)
    return np.stack(picked)  # (doses, s, p)


def _pick_draws(reach: np.ndarray, noise: np.ndarray, dose: float) -> np.ndarray:
    """DRAWS candidates picked with weight exp(−dose × reach), without replacement:
    those with the largest log weight plus Gumbel noise (Kool et al. 2019, the Gumbel-top-k
    trick, https://arxiv.org/abs/1903.06059).
    The noise is shared across doses, so that the picks change with the dose alone.
    """
    keys = -dose * reach + noise  # (CANDIDATES,)
    return np.argsort(keys)[-DRAWS:]  # (s,)


# -------------------------------------------------------------------------------------
# the positive control
# -------------------------------------------------------------------------------------


def _draw_stand_ins(tables: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """A table of the defaults at each real table's schema: the slow test's, and REPLICATES more."""
    tasks = []
    for table in tables.to_dict('records'):
        tasks.append((table['position'], json.loads(table['schema'])))
    with ProcessPoolExecutor() as pool:
        drawn = list(pool.map(_draw_stand_in, tasks))  # t × ((p,), (REPLICATES, p))
    stand_ins = []
    replicates = []
    for test_in, replicate_ins in drawn:
        stand_ins.append(test_in)
        replicates.append(replicate_ins)
    return np.stack(stand_ins), np.stack(replicates, axis=1)  # (t, p), (REPLICATES, t, p)


def _draw_stand_in(task: tuple[int, dict]) -> tuple[np.ndarray, np.ndarray]:
    """A real table's stand-in at the slow test's key (tests/test_fidelity_flat.py),
    and REPLICATES more.
    """
    position, schema = task
    scm = Scm.flat(**schema)
    test_in = measure_draw(scm, SEED + 2, position)  # (p,)
    replicate_ins = []
    for replicate in range(REPLICATES):
        index = position * REPLICATES + replicate
        replicate_ins.append(measure_draw(scm, REPLICATE_SEED, index))
    return test_in, np.stack(replicate_ins)  # (p,), (REPLICATES, p)


# -------------------------------------------------------------------------------------
# one arm's statistics
# -------------------------------------------------------------------------------------


def _report_draws(
    cell: dict, real: np.ndarray, draws: np.ndarray, sources: np.ndarray, named_gaps: set[str]
) -> list[dict]:
    """Recall per axis and the axes it fails, the precision and its tables at the top,
    and the odd one out.
    """
    recall = fidelity.recall(real, draws)
    records = []
    for axis, outside, gate in zip(AXES, recall.outside, gate_recall(recall.tables)):
        records.append(_record('outside', cell | {'axis': axis}, outside))
        records.append(_record('gate', cell | {'axis': axis}, gate))
    failing = _fail_recall(recall)
    records.append(_record('failing', cell, len(failing)))
    records.append(_record('failing_beyond_gaps', cell, len(failing - named_gaps)))
    records += _record_precision(cell, fidelity.precision(real, draws, sources))
    odd = _rank_odd_one_out(real, draws, sources)  # (t,)
    records.append(_record('odd_one_out', cell, odd.mean()))
    records.append(_record('odd_one_out_top', cell, np.sum(odd == 1)))
    return records


def _fail_recall(recall: fidelity.Recall) -> set[str]:
    """The axes on which more real tables lie outside their draws than recall's gate allows."""
    failing = set()
    for axis, outside, gate in zip(AXES, recall.outside, gate_recall(recall.tables)):
        if outside > gate:
            failing.add(axis)
    return failing


def _record_precision(cell: dict, precision: fidelity.Precision) -> list[dict]:
    """The precision, and the real tables at its top and at its bottom."""
    return [
        _record('precision', cell, precision.share),
        _record('top', cell, np.sum(precision.per_table == 1)),
        _record('bottom', cell, np.sum(precision.per_table == 0)),
    ]


def _rank_odd_one_out(real: np.ndarray, draws: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Each real table's mean distance to its draws, ranked among each draw's mean distance
    to the other 39 tables of the pair (a tie counts half).
    Each axis is ranked among the real tables of other sources, as for the reach.
    """
    ranks = np.empty(len(real))
    for table in range(len(real)):
        others = real[sources != sources[table]]  # (others, p)
        pair = np.concatenate([real[[table]], draws[table]])  # (1 + s, p)
        codes = fidelity._rank_among(pair, others)  # (1 + s, p)
        gaps = np.abs(codes[:, None] - codes[None])  # (1 + s, 1 + s, p)
        # an axis only one of two tables shows costs 1, as for the reach
        shown = ~np.isnan(pair)  # (1 + s, p)
        gaps[shown[:, None] != shown[None]] = 1.0
        # an axis neither shows, or no real table of another source shows, costs 0
        gaps[np.isnan(gaps)] = 0.0
        # the distance to itself is 0, so the sum over the pair is the sum over the other s
        apart = gaps.mean(axis=2).sum(axis=1) / DRAWS  # (1 + s,)
        below = np.sum(apart[1:] < apart[0])
        tied = np.sum(apart[1:] == apart[0])
        ranks[table] = (below + tied / 2) / DRAWS
    return ranks  # (t,)


def _record(statistic: str, cell: dict, value: float) -> dict:
    # a dose, a replicate or an axis that does not apply is left blank
    blank = {'arm': '', 'dose': '', 'replicate': '', 'axis': ''}
    return {'statistic': statistic} | blank | cell | {'value': float(value)}


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    # fmt: on

    records = compare(args.arms)
    report = pd.DataFrame(records, columns=COLUMNS)
    report.to_csv(REPORT, index=False, lineterminator='\n')
