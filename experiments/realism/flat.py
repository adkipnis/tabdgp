"""flat.py compares what `Scm.flat()` draws with the real flat tables of mixedbench 1.0.18 (#93).

Each real table is prepared (preparation.py) and measured into its summary vector.
Each arm then draws 39 datasets at the real table's schema, measured the same way,
so the real table can be ranked among its own draws on every axis.
The arms are the defaults, the defaults with independent covariates (`dependence='none'`,
the negative control) and TabICL v2's prior, which states no column types.
flat.ipynb reads the report.

pipeline:
---------
mixedbench's flat sample
-> each source's part, by a fixed split                             split_sources
-> each table from the cache, prepared                              preparation.prepare_tables
-> its schema (the overrides that restate it) and its stratum       _state_schema, _find_stratum
-> its summary vector                                               measure
-> flat-real.csv, and flat-left-out.csv with a reason per table
per arm and stratum:
-> 39 draws at each real table's schema, measured                   run, draw_scm, _draw_tabicl
-> flat-draws-<arm>-<stratum>.csv.gz
per part:
-> the tables outside each size field, the distance of the
   type mix and the levels to the fields' own draws                 report, _report_schema,
                                                                    measure_schema
per stratum:
-> the two-sample test and the distances between the two parts     _report_parts
-> per arm and part: recall per axis against its gate, the precision
   at 5, 3 and 10 neighbors, the two-sample test and the distance
   per axis                                                         _report_arm
-> flat-report.csv

Run from the repository root. The tables inside the default sizes take minutes on a laptop;
the large tables' measure and the draws of the tables outside run on the cluster (flat.sbatch).
The TabICL arm needs its own dependency group:

    uv run --group registry python experiments/fidelity/flat.py measure --cache <dir>
    uv run --group registry python experiments/fidelity/flat.py run default inside
    uv run --group registry python experiments/fidelity/flat.py run independent inside
    uv run --group registry --group tabicl python experiments/fidelity/flat.py run tabicl inside
    uv run --group registry python experiments/fidelity/flat.py report --strata inside
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
from preparation import Prepared, prepare, prepare_tables
from scipy.stats import binom

from tabdgp import Scm, draw_dataset, fidelity, summary
from tabdgp.column import Column, ColumnType
from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome
from tabdgp.scm import LeveledType

# =====================================================================================
# the files, the arms, the sizes and the gates
# =====================================================================================

HERE = Path(__file__).parent
REAL = HERE / 'flat-real.csv'  # a row per measured table
LEFT_OUT = HERE / 'flat-left-out.csv'  # a row per table the preparation empties
REPORT = HERE / 'flat-report.csv'  # a row per statistic, arm, part, stratum and axis
SEED = 2026
# draws per real table and arm, so that 2 / (DRAWS + 1) = 5 % of the real tables
# fall outside their draws' range on an axis if they are draws of the generator
DRAWS = 39
PERMUTATIONS = 100  # of the two-sample test's and the distances' null
SCHEMA_DRAWS = 1000  # of the defaults, for the type mix and the levels
# the gates of the fidelity checks, which change like a default, with an issue first:
# recall's by gate_recall, and these
PRECISION_FLOOR = 0.25  # the least share of draws within their real table's reach
OUTSIDE_SHARE = 0.02  # the most real tables beyond a limit of the sizes
SCHEMA_DISTANCE = 0.1  # the most distance of an entry of MIX to the drawn schemas

Arm = Literal['default', 'independent', 'tabicl']
Part = Literal[
    'fitting', 'certifying'
]  # the hyperprior is fitted on one and certified on the other
# inside the sizes the defaults draw, outside them, or too large to pair with draws
Stratum = Literal['inside', 'outside', 'large']
ARMS: tuple[Arm, ...] = get_args(Arm)
PARTS: tuple[Part, ...] = get_args(Part)
PAIRED: tuple[Stratum, ...] = ('inside', 'outside')
IDENTITY = ['position', 'source', 'object', 'part', 'stratum', 'response_type', 'schema']
AXES = list(summary.AXES)
TYPES: tuple[ColumnType, ...] = get_args(ColumnType)
# the type mix and the levels, read off a table's schema and compared with drawn schemas
MIX = [f'{type}_share' for type in TYPES] + ['levels_median', 'levels_max']
# a table past one of these is measured once on the cluster and never drawn:
# the relations loop over the pairs of columns, the design holds rows × design columns
MOST_COLUMNS = 300
MOST_DESIGN_COLUMNS = 3000
MOST_CELLS = 10**8

# =====================================================================================
# the real tables
# =====================================================================================


def measure(cache: Path, large: bool) -> None:
    """Writes the measured tables and the left-out ones.
    The large tables are measured by a run of their own, each run keeping the other's rows:
    after a change to the preparation or to mixedbench's version, both runs are owed.
    """
    measured = {}
    if REAL.exists():
        for record in pd.read_csv(REAL, dtype=str, keep_default_na=False).to_dict('records'):
            if (record['stratum'] == 'large') != large:
                measured[int(record['position'])] = record
    parts = split_sources()
    left_out = []
    for position, row, prepared in prepare_tables(cache):
        identity = {'source': row['source'], 'object': row['object']}
        # a reason in place of the prepared table leaves it out
        if isinstance(prepared, str):
            left_out.append(identity | {'reason': prepared})
            continue
        schema = _state_schema(prepared.covariates, prepared.outcome)
        stratum = _find_stratum(prepared)
        if (stratum == 'large') != large:
            continue
        vector = summary.measure(prepared.covariates, prepared.outcome)  # (p,)
        described = {
            'position': str(position),
            'part': parts[row['source']],
            'stratum': stratum,
            'response_type': row['response_type'],
            'schema': json.dumps(schema),
        }
        measured[position] = identity | described | _format_vector(vector)
    ordered = [measured[position] for position in sorted(measured)]
    _write_csv(pd.DataFrame(ordered, columns=IDENTITY + AXES), REAL)
    if not large:
        _write_csv(pd.DataFrame(left_out, columns=['source', 'object', 'reason']), LEFT_OUT)


# -------------------------------------------------------------------------------------
# the flat sample -> each source's part, each table prepared with its schema and stratum
# -------------------------------------------------------------------------------------


def split_sources() -> dict[str, Part]:
    """Half the sources to each part, so that no source's tables are in both."""
    from mixedbench import registry
    from mixedbench.registry.row import read_csv

    flat = read_csv(registry.path('flat.csv'))
    sources = sorted(set(flat['source']))
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(sources)
    half = len(sources) // 2
    parts: dict[str, Part] = {}
    for rank, source in enumerate(shuffled.tolist()):
        parts[source] = 'fitting' if rank < half else 'certifying'
    return parts


def _state_schema(covariates: Covariates, outcome: Outcome | None) -> dict:
    """The overrides of `Scm.flat` that restate the table: its rows, each column's type, y's."""
    stated = []
    for column in covariates.metadata.values():
        stated.append(_state_column(column))
    schema = {'rows': covariates.rows, 'columns': stated}
    if outcome is None:
        schema['outcome_source'] = 'none'
    else:
        schema['outcome_column'] = _state_column(outcome.metadata['y'])
    return schema


def _state_column(column: Column) -> str | list:
    """A column as `Scm` states one: its type, with k where k is free."""
    if column.type in get_args(LeveledType):
        return [column.type, column.levels]
    return column.type


def measure_schema(schema: dict) -> dict[str, float]:
    """What the schema check reads of a stated schema: the rows, the design columns and MIX."""
    types = []
    levels = []
    for stated in schema['columns']:
        # a column with levels is stated as its type and k
        if isinstance(stated, list):
            type, k = stated
            levels.append(k)
        else:
            type = stated
        types.append(type)
    # a column of k levels takes k − 1 design columns, any other column one
    design_columns = len(types) - len(levels) + sum(k - 1 for k in levels)
    measured = {'rows': schema['rows'], 'design_columns': design_columns}
    for type in TYPES:
        measured[f'{type}_share'] = types.count(type) / len(types)
    measured['levels_median'] = float(np.median(levels)) if levels else math.nan
    measured['levels_max'] = max(levels) if levels else math.nan
    return measured


def measure_real_schemas(real: pd.DataFrame) -> pd.DataFrame:
    """The real tables' measured schemas, a row per table."""
    measured = [measure_schema(json.loads(schema)) for schema in real['schema']]
    return pd.DataFrame(measured, index=real.index)


def _find_stratum(prepared: Prepared) -> Stratum:
    """Whether the defaults draw the table's sizes, an override does, or it is too large to pair."""
    rows = prepared.covariates.rows
    metadata = prepared.covariates.metadata
    design_columns = sum(column.design_columns for column in metadata.values())
    cells = rows * design_columns
    if len(metadata) > MOST_COLUMNS or design_columns > MOST_DESIGN_COLUMNS or cells > MOST_CELLS:
        return 'large'
    beyond = find_outside(rows, design_columns)
    return 'outside' if any(beyond.values()) else 'inside'


def find_outside(rows: int | pd.Series, design_columns: int | pd.Series) -> dict:
    """Whether a table, or each of a column of tables, lies beyond each limit of the sizes
    the defaults draw.
    """
    scm = Scm.flat()
    return {
        f'rows < {scm.rows.low}': rows < scm.rows.low,
        f'rows > {scm.rows.high}': rows > scm.rows.high,
        f'design_columns > {scm.design_columns.high}': design_columns > scm.design_columns.high,
        # the drawn budget is cut at half the rows
        'design_columns > rows / 2': design_columns > rows // 2,
    }


# -------------------------------------------------------------------------------------
# the files' format
# -------------------------------------------------------------------------------------


def _format_vector(vector: np.ndarray) -> dict[str, str]:
    """A summary vector by axis at 8 significant digits, which a rerun on another machine
    reproduces, blank where the table lacks the axis.
    """
    formatted = {}
    for axis, value in zip(AXES, vector.tolist()):
        formatted[axis] = '' if math.isnan(value) else f'{value:.8g}'
    return formatted


def _round_vector(vector: np.ndarray) -> np.ndarray:
    """A summary vector as the files hold it, so that a draw ties with a real table alike,
    whether it is read from a file or drawn anew.
    """
    rounded = []
    for value in _format_vector(vector).values():
        rounded.append(float(value) if value else math.nan)
    return np.array(rounded)  # (p,)


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    # the same bytes on every system and run: one line end, no timestamp in a gzip header
    compression = {'method': 'gzip', 'mtime': 0} if path.suffix == '.gz' else None
    table.to_csv(path, index=False, lineterminator='\n', compression=compression)


def path_draws(arm: Arm, stratum: Stratum) -> Path:
    return HERE / f'flat-draws-{arm}-{stratum}.csv.gz'


# =====================================================================================
# the paired draws
# =====================================================================================


def run(arm: Arm, stratum: Stratum) -> None:
    """Writes the arm's draws for one stratum: DRAWS summary vectors per real table."""
    real = pd.read_csv(REAL)
    paired = real[real['stratum'] == stratum]
    records = []
    for table in paired.to_dict('records'):
        position = table['position']
        schema = json.loads(table['schema'])
        match arm:
            case 'default':
                vectors = draw_scm(position, schema)
            case 'independent':
                vectors = draw_scm(position, schema | {'dependence': 'none'})
            case 'tabicl':
                vectors = _draw_tabicl(position, schema)
        for draw, vector in enumerate(vectors):
            records.append({'position': position, 'draw': draw} | _format_vector(vector))
    draws = pd.DataFrame(records, columns=['position', 'draw', *AXES])
    _write_csv(draws, path_draws(arm, stratum))


def draw_scm(position: int, overrides: dict) -> list[np.ndarray]:
    """DRAWS datasets of `Scm.flat` under the overrides, measured as the files hold them."""
    scm = Scm.flat(**overrides)
    vectors = []
    for draw in range(DRAWS):
        # a table's keys follow its position in the flat sample, whichever tables are left out
        vectors.append(measure_draw(scm, SEED, position * DRAWS + draw))  # (p,)
    return vectors


def measure_draw(scm: Scm, seed: int, index: int) -> np.ndarray:
    """The summary vector of the dataset at a key, as the files hold it."""
    dataset = draw_dataset(seed, index, scm)
    vector = summary.measure(dataset.covariates, dataset.outcome)
    return _round_vector(vector)  # (p,)


def _draw_tabicl(position: int, schema: dict) -> list[np.ndarray]:
    """DRAWS datasets of TabICL v2's prior at the table's rows and columns, measured.
    The prior states no types, so each column is read as a real table's numbers are,
    and y by the task: a regression's is continuous, a classification's categorical.
    """
    # torch and tabicl are the dependency group `tabicl`, which only this arm needs
    import torch
    from tabicl.prior import PriorDataset

    stated = schema.get('outcome_column')
    regression = stated in [None, 'continuous', 'count']
    if stated == 'binary':
        classes = 2
    elif regression:
        classes = 0
    else:
        classes = stated[1]
    # the prior reads the global generators, so each table seeds them
    seed = SEED + position
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    columns = len(schema['columns'])
    prior = PriorDataset(
        regression=regression,
        batch_size=DRAWS,
        batch_size_per_gp=1,  # each draw with hyperparameters of its own
        min_features=columns,
        max_features=columns,
        max_classes=classes,
        max_seq_len=schema['rows'],
        prior_type='graph_scm',  # the prior TabICL v2 is pretrained on
        n_jobs=1,
    )
    features, targets, kept, _, _ = prior.get_batch()  # (s, n, c), (s, n), (s,)
    vectors = []
    for draw in range(DRAWS):
        # the prior drops its constant columns and pads the block with zeros
        table = pd.DataFrame(features[draw, :, : kept[draw]].numpy())
        if stated is None:
            prepared = prepare(table, None, None)
        else:
            table['response'] = targets[draw].numpy()
            response_type = 'continuous' if regression else 'categorical'
            prepared = prepare(table, 'response', response_type)
        vectors.append(summary.measure(prepared.covariates, prepared.outcome))  # (p,)
    return vectors


# =====================================================================================
# the report
# =====================================================================================


def report(arms: list[Arm], strata: list[Stratum]) -> None:
    """Writes every statistic of the report, a row per statistic, arm, part, stratum and axis."""
    real = pd.read_csv(REAL)
    records = _report_schema(real)
    for stratum in strata:
        records += _report_parts(real, stratum)
        for arm in arms:
            draws = pd.read_csv(path_draws(arm, stratum))
            records += _report_arm(arm, stratum, real, draws)
    columns = ['statistic', 'arm', 'part', 'stratum', 'axis', 'value']
    _write_csv(pd.DataFrame(records, columns=columns), REPORT)


# -------------------------------------------------------------------------------------
# the real tables alone: their sizes, their schemas and their two parts
# -------------------------------------------------------------------------------------


def _report_schema(real: pd.DataFrame) -> list[dict]:
    """Per part: the share of the real tables outside each size field's support, and the
    distance of the type mix and the levels between the tables inside and the defaults' draws,
    beside each side's mean and the share of its tables that show the axis.
    """
    drawn = draw_schemas()
    records = _record_mix({'arm': 'default', 'part': 'every', 'stratum': 'inside'}, drawn[MIX])
    for part in PARTS:
        tables = real[real['part'] == part]
        cell = {'arm': 'real', 'part': part, 'stratum': 'every'}
        schemas = measure_real_schemas(tables)
        outside = find_outside(schemas['rows'], schemas['design_columns'])
        shares = [float(beyond.mean()) for beyond in outside.values()]
        records += _record_axes('outside_share', cell, list(outside), shares)

        inside = schemas[tables['stratum'] == 'inside']
        cell = {'arm': 'real', 'part': part, 'stratum': 'inside'}
        records += _record_mix(cell, inside[MIX])
        seeds = [SEED, len(ARMS) + 1, PARTS.index(part)]
        rng = np.random.default_rng(seeds)
        real_mix = inside[MIX].to_numpy()  # (t, 7)
        drawn_mix = drawn[MIX].to_numpy()  # (SCHEMA_DRAWS, 7)
        records += _record_distances('schema_distance', real_mix, drawn_mix, MIX, rng, cell)
    return records


def draw_schemas() -> pd.DataFrame:
    """The measured schemas of SCHEMA_DRAWS datasets of the defaults, a row per dataset."""
    scm = Scm.flat()
    drawn = []
    for index in range(SCHEMA_DRAWS):
        dataset = draw_dataset(SEED + 1, index, scm)  # a seed apart from the paired draws'
        drawn.append(measure_schema(_state_schema(dataset.covariates, dataset.outcome)))
    return pd.DataFrame(drawn)


def _record_mix(cell: dict, mix: pd.DataFrame) -> list[dict]:
    """Each entry of the type mix and the levels: its mean over the tables that show it,
    and their share.
    """
    axes = list(mix.columns)
    records = _record_axes('schema_mean', cell, axes, mix.mean())
    records += _record_axes('schema_shown', cell, axes, mix.notna().mean())
    return records


def _record_axes(
    statistic: str, cell: dict, axes: list[str], values: list | np.ndarray
) -> list[dict]:
    records = []
    for axis, value in zip(axes, values):
        records.append({'statistic': statistic, **cell, 'axis': axis, 'value': float(value)})
    return records


def _record_distances(
    statistic: str,
    a: np.ndarray,
    b: np.ndarray,
    axes: list[str],
    rng: np.random.Generator,
    cell: dict,
) -> list[dict]:
    """The distance per axis between two samples, and its p-value."""
    comparison = fidelity.distances(a, b, rng, PERMUTATIONS)
    records = _record_axes(statistic, cell, axes, comparison.statistic)
    records += _record_axes(f'{statistic}_p', cell, axes, comparison.p_value)
    return records


def _report_parts(real: pd.DataFrame, stratum: Stratum) -> list[dict]:
    """The two-sample test and the distances between the two parts of a stratum's real tables,
    the reference for an arm's: real tables of other sources differ this much.
    Beside them, the share of each part's tables that lack an axis.
    """
    records = []
    vectors = {}
    for part in PARTS:
        tables = real[(real['part'] == part) & (real['stratum'] == stratum)]
        vectors[part] = tables[AXES].to_numpy()  # (t, p)
        cell = {'arm': 'real', 'part': part, 'stratum': stratum}
        missing_share = np.isnan(vectors[part]).mean(axis=0)  # (p,)
        records += _record_axes('missing_share', cell, AXES, missing_share)
    cell = {'arm': 'real', 'part': 'fitting vs certifying', 'stratum': stratum}
    seeds = [SEED, len(ARMS), PAIRED.index(stratum)]
    records += _report_two_samples(vectors['fitting'], vectors['certifying'], seeds, cell)
    return records


def _report_two_samples(a: np.ndarray, b: np.ndarray, seeds: list[int], cell: dict) -> list[dict]:
    """The two-sample test of two samples of summary vectors, and their distance per axis."""
    rng = np.random.default_rng(seeds)
    test = fidelity.c2st(a, b, rng, PERMUTATIONS)
    records = [
        {'statistic': 'c2st', **cell, 'value': test.statistic},
        {'statistic': 'c2st_p', **cell, 'value': test.p_value},
    ]
    records += _record_distances('distance', a, b, AXES, rng, cell)
    return records


# -------------------------------------------------------------------------------------
# an arm's draws against the real tables
# -------------------------------------------------------------------------------------


def _report_arm(arm: Arm, stratum: Stratum, real: pd.DataFrame, draws: pd.DataFrame) -> list[dict]:
    """Recall, precision, the two-sample test and the distances of one arm in one stratum,
    per part. The precision's neighbors are the real tables of the same part and stratum.
    """
    records = []
    for part in PARTS:
        cell = {'arm': arm, 'part': part, 'stratum': stratum}
        tables = real[(real['part'] == part) & (real['stratum'] == stratum)]
        real_vectors = tables[AXES].to_numpy()  # (t, p)
        draw_vectors = pair_draws(draws, tables)  # (t, s, p)

        recall = fidelity.recall(real_vectors, draw_vectors)
        per_axis = {
            'tables': recall.tables,
            'outside': recall.outside,
            'below': np.sum(recall.ranks == 0, axis=0),  # the tables under every draw
            'gate': gate_recall(recall.tables),
            'mean_rank': recall.mean_rank,
        }
        for statistic, values in per_axis.items():
            records += _record_axes(statistic, cell, AXES, values)
        # the gate reads the precision at 5 neighbors, and 3 and 10 show how far it moves
        statistics = {'precision': 5, 'precision_3': 3, 'precision_10': 10}
        sources = tables['source'].to_numpy()
        for statistic, neighbors in statistics.items():
            precision = fidelity.precision(real_vectors, draw_vectors, sources, neighbors)
            records.append({'statistic': statistic, **cell, 'value': precision.share})
        # two samples of t tables each: the real ones and the first draw of each
        seeds = [SEED, ARMS.index(arm), PARTS.index(part), PAIRED.index(stratum)]
        records += _report_two_samples(real_vectors, draw_vectors[:, 0], seeds, cell)
    return records


def pair_draws(draws: pd.DataFrame, tables: pd.DataFrame) -> np.ndarray:
    """The draws of the tables, DRAWS per table in the tables' order."""
    own = draws[draws['position'].isin(tables['position'])]
    # check that the draws are these tables': DRAWS per table, in the tables' order
    expected = np.repeat(tables['position'].to_numpy(), DRAWS)
    if not np.array_equal(own['position'].to_numpy(), expected):
        raise ValueError('the draws are not those of the real tables: run them again')
    return own[AXES].to_numpy().reshape(len(tables), DRAWS, len(AXES))  # (t, s, p)


def gate_recall(tables: np.ndarray) -> np.ndarray:
    """The most real tables that may lie outside their draws' range before an axis fails:
    5 % lie outside under a calibrated generator, and the tolerance is the quantile
    1 − 0.01 / p of that binomial count, over the p axes.
    """
    return binom.ppf(1 - 0.01 / len(AXES), tables, 2 / (DRAWS + 1))  # (p,)


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    measuring = steps.add_parser('measure')
    measuring.add_argument('--cache', type=Path, required=True, help="mixedbench's cache of its sources")
    measuring.add_argument('--large', action='store_true', help='the large tables alone, on the cluster')
    running = steps.add_parser('run')
    running.add_argument('arm', choices=ARMS)
    running.add_argument('stratum', choices=PAIRED)
    reporting = steps.add_parser('report')
    reporting.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    reporting.add_argument('--strata', nargs='+', choices=PAIRED, default=list(PAIRED))
    args = parser.parse_args()
    # fmt: on

    match args.step:
        case 'measure':
            measure(args.cache, args.large)
        case 'run':
            run(args.arm, args.stratum)
        case 'report':
            report(args.arms, args.strata)
