"""flat.py compares what `Scm.flat()` draws with the real flat tables of mixedbench 1.0.22 (#112).

Each real table is prepared (preparation.py) and measured into its summary vector.
The real tables of the certifying part, which no choice of axes or measures has read, are each
ranked among 99 draws at their own schema.
Three arms draw: the defaults, the defaults with independent covariates (`dependence='none'`) and
TabICL v2's prior. The real tables of the fitting part serve as a fourth arm.
What the arms should show is fixed in #112 before the run (EXPECTATIONS).
All arms are judged on the summary axes, so a last check asks what these miss: how well two models
predict y on the real tables and on the defaults' draws (skill.py).
flat.ipynb reads the report.

pipeline:
---------
plan:
-> flat-setup.json, refused where one differs                       plan, _state_setup
measure: mixedbench's flat sample
-> each source's part, by a fixed split                             split_sources
-> each table from the cache, prepared                              preparation.prepare_tables
-> its schema (the overrides that restate it) and its stratum       _state_schema, _find_stratum
-> its summary vector -> flat-real.csv, and flat-left-out.csv
   with a reason per table                                          measure
run: per arm
-> 99 draws at each real table's schema, measured
   -> flat-draws-<arm>.csv.gz                                       draw_tables, _draw_tabicl
predict:
-> the models' skills on the real tables and the defaults' draws
   -> flat-skills.csv.gz                                            predict
report:
-> the tables outside each size field, the distance of the
   type mix and the levels to the fields' own draws                 _report_schema, measure_schema
-> per arm: the four measures and their verdicts, by table size
   too, and what explains them                                      _report_arm, judge_draws
-> the real tables of the fitting part against the others           _report_real_arm
-> the independent covariates against the defaults                  _report_changes
-> the skills against y's relation                                  _report_skills
-> flat-report.csv

Run from the repository root, on the cluster (flat.sbatch). Every step needs committed code and
refuses a setup that differs from the plan's. The steps in order, the large tables measured last:

    uv run --group registry --group tabicl python experiments/realism/flat.py plan
    ... flat.py measure --cache <dir>
    ... flat.py measure --cache <dir> --large
    ... flat.py run default | independent | tabicl
    ... flat.py predict --cache <dir>
    ... flat.py report
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
from preparation import Prepared, prepare, prepare_tables
from skill import SKILLS, measure_skills

from tabdgp import Scm, draw_dataset, realism, summary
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
SKILL = HERE / 'flat-skills.csv.gz'  # a row per table and draw, the real table as draw -1
REPORT = HERE / 'flat-report.csv'  # a row per arm, measure, set of tables and axis
SETUP = HERE / 'flat-setup.json'  # the lock
SEED = 2026
DRAWS = 99  # per real table and arm
PERMUTATIONS = 100  # of the two-sample test's and the distances' null
SCHEMA_DRAWS = 1000  # of the defaults, for the type mix and the levels
WORKERS = int(os.environ.get('SLURM_CPUS_PER_TASK', '6'))  # a Slurm job's CPUs
# the schema check's gates, which change like a default, with an issue first
# (the content check's are realism.py's)
OUTSIDE_SHARE = 0.02  # the most real tables beyond a limit of the sizes
SCHEMA_DISTANCE = 0.1  # the most distance of an entry of MIX to the drawn schemas

# the real tables of the fitting part serve as an arm too, the same ones for every held-out table
Arm = Literal['default', 'independent', 'tabicl', 'real']
Part = Literal[
    'fitting', 'certifying'
]  # the hyperprior is fitted on one and certified on the other
# inside the sizes the defaults draw, outside them, or too large to pair with draws
Stratum = Literal['inside', 'outside', 'large']
ARMS: tuple[Arm, ...] = get_args(Arm)
DRAWN: tuple[Arm, ...] = ('default', 'independent', 'tabicl')
IDENTITY = ['position', 'source', 'object', 'part', 'stratum', 'response_type', 'schema']
AXES = list(summary.AXES)
TYPES: tuple[ColumnType, ...] = get_args(ColumnType)
# what the arms should show, fixed in #112 before the run
RELATION_AXES = [
    'count_relation_max',
    'binary_relation_max',
    'categorical_relation_max',
    'ordered_relation_max',
    'corrected_pair_relation_median',
    'corrected_relation_median',
    'corrected_relation_p90',
    'condition_index',
    'leverage',
]
WITHOUT_EXPECTATION = ['not_monotone_p90', 'y_relation']
EXPECTATIONS = {
    # independent covariates change the bias of the defaults by
    'most_relation_change': -0.10,  # on each relation axis
    'most_other_change': 0.05,  # either way, on each axis of a single column or of y alone
    # the real tables of the fitting part fail the bias or the dispersion on
    'most_failing_axes': 4,
}
# the outside check's tables
PREDICTED_TYPES: list[ColumnType] = ['continuous', 'count', 'binary']
FEWEST_ROWS = 50
# the type mix and the levels, read off a table's schema and compared with drawn schemas
MIX = [f'{type}_share' for type in TYPES] + ['levels_median', 'levels_max']
# a table past one of these is measured once on the cluster and never drawn:
# the relations loop over the pairs of columns, the design holds rows × design columns
MOST_COLUMNS = 300
MOST_DESIGN_COLUMNS = 3000
MOST_CELLS = 10**8

# =====================================================================================
# the setup lock
# =====================================================================================


def plan() -> None:
    """Writes the setup, refusing to replace one that differs: a changed setup is a new study."""
    setup = _state_setup()
    if SETUP.exists() and json.loads(SETUP.read_text()) != setup:
        raise RuntimeError(f'{SETUP} holds another setup: move it aside to start a new study')
    SETUP.write_text(json.dumps(setup, indent=1) + '\n')


def refuse_other_setup() -> None:
    """A step runs only the planned setup, at the planned commit."""
    if not SETUP.exists() or json.loads(SETUP.read_text()) != _state_setup():
        raise RuntimeError(f'the setup differs from {SETUP}: plan first')


def _state_setup() -> dict:
    """Everything the results depend on."""
    packages = ['bayesvet', 'mixedbench', 'numpy', 'scikit-learn', 'scipy', 'tabicl']
    return {
        'commit': read_commit(),
        'versions': {package: version(package) for package in packages},
        'seed': SEED,
        'draws': DRAWS,
        'arms': list(ARMS),
        'axes': AXES,
        'gates': {
            'tolerance': realism.TOLERANCE,
            'neighbors': realism.NEIGHBORS,
            'fewest_tables': realism.FEWEST_TABLES,
            'fewest_draws': realism.FEWEST_DRAWS,
            'resamplings': realism.RESAMPLINGS,
            'outside_share': OUTSIDE_SHARE,
            'schema_distance': SCHEMA_DISTANCE,
        },
        'expectations': EXPECTATIONS | {'relation_axes': RELATION_AXES},
        'skills': {'types': PREDICTED_TYPES, 'fewest_rows': FEWEST_ROWS},
    }


def read_commit() -> str:
    """The commit the code runs at, refused where the code or the pinned packages differ from it."""
    code = ['--', '*.py', 'pyproject.toml', 'uv.lock']
    status = ['git', 'status', '--porcelain', '--untracked-files=no', *code]
    changed = subprocess.run(status, capture_output=True, text=True, check=True)
    if changed.stdout:
        raise RuntimeError(f'the code differs from its commit:\n{changed.stdout}')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    return head.stdout.strip()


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


def path_draws(arm: Arm) -> Path:
    return HERE / f'flat-draws-{arm}.csv.gz'


# =====================================================================================
# the paired draws
# =====================================================================================


def run(arm: Arm) -> None:
    """Writes the arm's DRAWS summary vectors per real table."""
    tables = select_tables(pd.read_csv(REAL), arm)
    records = []
    for position, vectors in zip(tables['position'], draw_tables(arm, tables)):
        for draw, vector in enumerate(vectors):
            records.append({'position': position, 'draw': draw} | _format_vector(vector))
    _write_csv(pd.DataFrame(records, columns=['position', 'draw', *AXES]), path_draws(arm))


def select_tables(real: pd.DataFrame, arm: Arm) -> pd.DataFrame:
    """The held-out real tables that an arm is judged on: all but the one too large to draw."""
    paired = real[(real['part'] == 'certifying') & (real['stratum'] != 'large')]
    if arm != 'tabicl':
        return paired
    # TabICL's prior states no column types, so it is judged where every covariate is continuous
    continuous = []
    for schema in map(json.loads, paired['schema']):
        continuous.append(all(stated == 'continuous' for stated in schema['columns']))
    return paired[continuous]


def draw_tables(arm: Arm, tables: pd.DataFrame) -> np.ndarray:
    """An arm's DRAWS summary vectors per real table, as the files hold them."""
    positions = tables['position'].tolist()
    with ProcessPoolExecutor(WORKERS) as pool:
        draws = list(pool.map(_draw_table, [arm] * len(tables), positions, tables['schema']))
    return np.stack(draws)  # (t, s, p)


def _draw_table(arm: Arm, position: int, schema: str) -> np.ndarray:
    """An arm's draws at one real table's schema (s, p)."""
    stated = json.loads(schema)
    if arm == 'tabicl':
        return _draw_tabicl(position, stated)
    if arm == 'independent':
        stated['dependence'] = 'none'
    scm = Scm.flat(**stated)
    # a table's keys follow its position in the flat sample, whichever tables are left out
    first = position * DRAWS
    return np.stack([measure_draw(scm, SEED, first + draw) for draw in range(DRAWS)])


def measure_draw(scm: Scm, seed: int, index: int) -> np.ndarray:
    """The summary vector of the dataset at a key, as the files hold it."""
    dataset = draw_dataset(seed, index, scm)
    vector = summary.measure(dataset.covariates, dataset.outcome)
    return _round_vector(vector)  # (p,)


def _draw_tabicl(position: int, schema: dict) -> np.ndarray:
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
        vectors.append(_round_vector(summary.measure(prepared.covariates, prepared.outcome)))
    return np.stack(vectors)  # (s, p)


# =====================================================================================
# the outside check
# =====================================================================================


def predict(cache: Path) -> None:
    """Writes how well the models predict y on each real table and on each of the defaults' draws."""
    tables = select_predicted(select_tables(pd.read_csv(REAL), 'default'))
    positions = tables['position'].tolist()
    prepared = {position: table for position, _, table in prepare_tables(cache, positions)}
    ordered = [prepared[position] for position in positions]
    # a task per draw and not per table, since the widest table's forests take a day on one CPU
    keys = [(position, draw) for position in positions for draw in range(DRAWS)]
    schemas = dict(zip(positions, tables['schema']))
    with ProcessPoolExecutor(WORKERS) as pool:
        real_skills = pool.map(_measure_real_skills, positions, ordered)
        draw_skills = pool.map(
            _measure_draw_skills, *zip(*keys), [schemas[position] for position, _ in keys]
        )
        records = []
        for position, skills in zip(positions, real_skills):
            records.append({'position': position, 'draw': -1} | dict(zip(SKILLS, skills)))
        for (position, draw), skills in zip(keys, draw_skills):
            records.append({'position': position, 'draw': draw} | dict(zip(SKILLS, skills)))
    ordered_skills = pd.DataFrame(records).sort_values(['position', 'draw'])
    _write_csv(ordered_skills, SKILL)


def select_predicted(tables: pd.DataFrame) -> pd.DataFrame:
    """The tables with a y that both models predict and enough rows for their folds."""
    kept = []
    for schema in map(json.loads, tables['schema']):
        type = schema.get('outcome_column')
        # a y with levels is stated as a list
        predicted = isinstance(type, str) and type in PREDICTED_TYPES
        kept.append(predicted and schema['rows'] >= FEWEST_ROWS)
    return tables[kept]


def _measure_real_skills(position: int, prepared: Prepared) -> np.ndarray:
    return measure_skills(prepared.covariates, prepared.outcome, SEED + position)


def _measure_draw_skills(position: int, draw: int, schema: str) -> np.ndarray:
    """The skills on the run's dataset at this key, on the same folds as its real table."""
    dataset = draw_dataset(SEED, position * DRAWS + draw, Scm.flat(**json.loads(schema)))
    return measure_skills(dataset.covariates, dataset.outcome, SEED + position)


# =====================================================================================
# the report
# =====================================================================================

COLUMNS = ['arm', 'measure', 'tables', 'axis', 'estimate', 'low', 'high', 'verdict']


def report() -> None:
    """Writes every number of the report, a row per arm, measure, set of tables and axis."""
    real = pd.read_csv(REAL)
    records = _report_schema(real)
    for arm in ('default', 'independent'):
        records += _report_arm(arm, 'all', select_tables(real, arm))
    # the defaults beside TabICL's prior, on the same tables
    for arm in ('default', 'tabicl'):
        records += _report_arm(arm, 'continuous', select_tables(real, 'tabicl'))
    records += _report_real_arm(real)
    records += _report_changes(real)
    records += _report_skills(real)
    _write_csv(pd.DataFrame(records, columns=COLUMNS), REPORT)


def _record(
    cell: dict, measure: str, axes: Sequence[str], values: Sequence[float] | np.ndarray
) -> list[dict]:
    """A number per axis, the axis blank for a number over all axes."""
    records = []
    for axis, value in zip(axes, values, strict=True):
        records.append({**cell, 'measure': measure, 'axis': axis, 'estimate': float(value)})
    return records


def _record_judgment(
    cell: dict, measure: str, axes: Sequence[str], judged: realism.Judgment
) -> list[dict]:
    """A measure per axis with its interval and its verdict."""
    records = _record(cell, measure, axes, judged.estimate)
    for record, low, high, verdict in zip(records, judged.low, judged.high, judged.verdict):
        record |= {'low': float(low), 'high': float(high), 'verdict': str(verdict)}
    return records


# -------------------------------------------------------------------------------------
# the schemas
# -------------------------------------------------------------------------------------


def _report_schema(real: pd.DataFrame) -> list[dict]:
    """The share of the certifying part's tables outside each size field's support, and the
    distance of the type mix and the levels between the tables inside and the defaults' draws,
    beside each side's mean and the share of its tables that show the axis.
    """
    tables = real[real['part'] == 'certifying']
    schemas = measure_real_schemas(tables)
    outside = find_outside(schemas['rows'], schemas['design_columns'])
    shares = [beyond.mean() for beyond in outside.values()]
    records = _record({'arm': 'default', 'tables': 'every'}, 'outside_share', list(outside), shares)

    inside = schemas[tables['stratum'] == 'inside'][MIX]
    drawn = draw_schemas()[MIX]
    cell = {'arm': 'default', 'tables': 'inside'}
    for side, mix in (('real', inside), ('drawn', drawn)):
        records += _record(cell, f'schema_{side}_mean', MIX, mix.mean())
        records += _record(cell, f'schema_{side}_shown', MIX, mix.notna().mean())
    rng = np.random.default_rng([SEED, len(ARMS)])
    records += _record_distances(cell, 'schema_distance', inside, drawn, MIX, rng)
    return records


def draw_schemas() -> pd.DataFrame:
    """The measured schemas of SCHEMA_DRAWS datasets of the defaults, a row per dataset."""
    scm = Scm.flat()
    drawn = []
    for index in range(SCHEMA_DRAWS):
        dataset = draw_dataset(SEED + 1, index, scm)  # a seed apart from the paired draws'
        drawn.append(measure_schema(_state_schema(dataset.covariates, dataset.outcome)))
    return pd.DataFrame(drawn)


def _record_distances(
    cell: dict,
    measure: str,
    a: pd.DataFrame | np.ndarray,
    b: pd.DataFrame | np.ndarray,
    axes: list[str],
    rng: np.random.Generator,
) -> list[dict]:
    """The distance per axis between two samples, and its p-value."""
    comparison = realism.distances(np.asarray(a), np.asarray(b), rng, PERMUTATIONS)
    records = _record(cell, measure, axes, comparison.statistic)
    return records + _record(cell, f'{measure}_p', axes, comparison.p_value)


def _record_two_samples(
    cell: dict, a: np.ndarray, b: np.ndarray, rng: np.random.Generator
) -> list[dict]:
    """The two-sample test of two samples of summary vectors, and their distance per axis."""
    test = realism.c2st(a, b, rng, PERMUTATIONS)
    records = _record(cell, 'c2st', [''], [test.statistic])
    records += _record(cell, 'c2st_p', [''], [test.p_value])
    return records + _record_distances(cell, 'distance', a, b, AXES, rng)


# -------------------------------------------------------------------------------------
# an arm's draws against their real tables
# -------------------------------------------------------------------------------------


def read_draws(arm: Arm, tables: pd.DataFrame) -> np.ndarray:
    """The arm's committed draws of the tables, DRAWS per table in the tables' order."""
    draws = pd.read_csv(path_draws(arm))
    own = draws[draws['position'].isin(tables['position'])]
    # check that the draws are these tables': DRAWS per table, in the tables' order
    expected = np.repeat(tables['position'].to_numpy(), DRAWS)
    if not np.array_equal(own['position'].to_numpy(), expected):
        raise ValueError('the draws are not those of the real tables: run them again')
    return own[AXES].to_numpy().reshape(len(tables), DRAWS, len(AXES))  # (t, s, p)


def judge_draws(arm: Arm, tables: pd.DataFrame, draws: np.ndarray) -> realism.Judgments:
    """The four measures' verdicts on an arm, which the slow tests read too."""
    rng = np.random.default_rng([SEED, ARMS.index(arm)])
    return realism.judge(tables[AXES].to_numpy(), draws, tables['source'].to_numpy(), rng)


def _report_arm(arm: Arm, name: str, tables: pd.DataFrame) -> list[dict]:
    """The four measures of an arm on a named set of tables, and what helps to explain them."""
    cell = {'arm': arm, 'tables': name}
    real = tables[AXES].to_numpy()  # (t, p)
    sources = tables['source'].to_numpy()  # (t,)
    draws = read_draws(arm, tables)  # (t, s, p)
    judged = judge_draws(arm, tables, draws)
    records = _record_judgment(cell, 'bias', AXES, judged.bias)
    records += _record_judgment(cell, 'dispersion', AXES, judged.dispersion)
    records += _record_judgment(cell, 'diversity', [''], judged.diversity)
    records += _record_judgment(cell, 'fidelity', [''], judged.fidelity)

    rng = np.random.default_rng([SEED, ARMS.index(arm), 1])
    # whether the fidelity's verdict depends on the neighbors
    for neighbors in (5, 10):
        fidelity = realism.measure_fidelity(real, draws, sources, neighbors).judge(sources, rng)
        records += _record_judgment(cell, f'fidelity_{neighbors}', [''], fidelity)
    # the axes that fail on the bias lower the fidelity too
    unbiased = judged.bias.verdict != 'fail'  # (p,)
    fidelity = realism.measure_fidelity(real[:, unbiased], draws[:, :, unbiased], sources)
    records += _record_judgment(cell, 'fidelity_unbiased', [''], fidelity.judge(sources, rng))

    paired = realism.rank_tables(real, draws)
    records += _record(cell, 'ranked_tables', AXES, paired.tables)
    records += _record(cell, 'pit_distance', AXES, paired.pit_distance)
    records += _record_values(cell, real, draws)
    # small and large tables apart, since opposite errors cancel
    rows = measure_real_schemas(tables)['rows'].to_numpy()
    large = rows > np.median(rows)  # (t,)
    for size, chosen in (('small', ~large), ('large', large)):
        part = realism.Ranks(ranks=paired.ranks[chosen])
        bias, dispersion = part.judge(sources[chosen], rng)
        sized = {'arm': arm, 'tables': f'{name}, {size}'}
        records += _record_judgment(sized, 'bias', AXES, bias)
        records += _record_judgment(sized, 'dispersion', AXES, dispersion)

    # two samples of t tables each: the real ones and the first draw of each
    return records + _record_two_samples(cell, real, draws[:, 0], rng)


def _record_values(cell: dict, real: np.ndarray, draws: np.ndarray) -> list[dict]:
    """Per axis, over the real tables that show it: the median real value, the median of their
    draws' medians and the share of the draws that show the axis too.
    """
    real_medians, drawn_medians, shown_shares = np.full((3, len(AXES)), np.nan)  # (p,) each
    for axis in range(len(AXES)):
        showing = ~np.isnan(real[:, axis])  # (t,)
        own = draws[showing, :, axis]  # (tables, s)
        if not showing.any():
            continue
        real_medians[axis] = np.median(real[showing, axis])
        shown_shares[axis] = np.mean(~np.isnan(own))
        drawn = own[~np.isnan(own).all(axis=1)]
        if len(drawn) > 0:
            drawn_medians[axis] = np.median(np.nanmedian(drawn, axis=1))
    records = _record(cell, 'real_median', AXES, real_medians)
    records += _record(cell, 'drawn_median', AXES, drawn_medians)
    return records + _record(cell, 'shown_share', AXES, shown_shares)


# -------------------------------------------------------------------------------------
# the expectations: the real tables of the fitting part, the independent covariates
# -------------------------------------------------------------------------------------


def _report_real_arm(real: pd.DataFrame) -> list[dict]:
    """The fitting part's real tables in place of the draws, the same ones for every table.
    The diversity is left out, since such draws are not at the real table's schema.
    """
    cell = {'arm': 'real', 'tables': 'all'}
    tables = select_tables(real, 'real')
    vectors = tables[AXES].to_numpy()  # (t, p)
    sources = tables['source'].to_numpy()  # (t,)
    others = real[real['part'] == 'fitting'][AXES].to_numpy()  # (s, p)
    draws = np.broadcast_to(others, (len(vectors), *others.shape))  # (t, s, p)
    rng = np.random.default_rng([SEED, ARMS.index('real')])
    bias, dispersion = realism.rank_tables(vectors, draws).judge(sources, rng)
    fidelity = realism.measure_fidelity(vectors, draws, sources).judge(sources, rng)
    records = _record_judgment(cell, 'bias', AXES, bias)
    records += _record_judgment(cell, 'dispersion', AXES, dispersion)
    records += _record_judgment(cell, 'fidelity', [''], fidelity)

    failing = np.sum((bias.verdict == 'fail') | (dispersion.verdict == 'fail'))
    met = failing <= EXPECTATIONS['most_failing_axes'] and fidelity.verdict[0] == 'pass'
    records += _record(cell, 'failing_axes', [''], [failing])
    records[-1]['verdict'] = 'met' if met else 'missed'
    return records + _record_two_samples(cell, vectors, others, rng)


def judge_difference(
    a: np.ndarray, b: np.ndarray, sources: np.ndarray, rng: np.random.Generator
) -> realism.Judgment:
    """The mean of a − b over the tables per axis (t, p), judged by the tolerance on both sides."""
    # the bias is 1/2 minus the mean rank, so it reads any difference put in the ranks' place
    return realism.Ranks(ranks=0.5 - (a - b)).judge_bias(sources, rng)


def _report_changes(real: pd.DataFrame) -> list[dict]:
    """How far independent covariates change the defaults' bias, table by table."""
    tables = select_tables(real, 'independent')
    vectors = tables[AXES].to_numpy()  # (t, p)
    default = realism.rank_tables(vectors, read_draws('default', tables)).ranks  # (t, p)
    independent = realism.rank_tables(vectors, read_draws('independent', tables)).ranks
    rng = np.random.default_rng([SEED, ARMS.index('independent'), 2])
    # a lower bias is a higher rank
    change = judge_difference(default, independent, tables['source'].to_numpy(), rng)
    enough = np.sum(~np.isnan(default - independent), axis=0) >= realism.FEWEST_TABLES  # (p,)
    records = _record_judgment({'arm': 'independent', 'tables': 'all'}, 'change', AXES, change)
    for record, judged in zip(records, enough):
        record['verdict'] = _check_change(record['axis'], record['estimate']) if judged else ''
    return records


def _check_change(axis: str, change: float) -> str:
    """Whether an axis changes as #112 expects, blank for an axis without an expectation."""
    if axis in WITHOUT_EXPECTATION:
        return ''
    if axis in RELATION_AXES:
        met = change <= EXPECTATIONS['most_relation_change']
    else:
        met = abs(change) < EXPECTATIONS['most_other_change']
    return 'met' if met else 'missed'


# -------------------------------------------------------------------------------------
# the outside check: the skills against y's relation
# -------------------------------------------------------------------------------------


def _report_skills(real: pd.DataFrame) -> list[dict]:
    """The real tables' ranks on the models' skills, and their distance to the ranks on y's
    relation, which the axes hold: a skill beyond the tolerance shows what they miss.
    """
    cell = {'arm': 'default', 'tables': 'predicted'}
    tables = select_predicted(select_tables(real, 'default'))
    sources = tables['source'].to_numpy()  # (t,)
    skills = pd.read_csv(SKILL)
    if skills['position'].unique().tolist() != tables['position'].tolist():
        raise ValueError('the skills are not those of the real tables: predict them again')
    values = skills[SKILLS].to_numpy().reshape(len(tables), 1 + DRAWS, len(SKILLS))
    skill = realism.rank_tables(values[:, 0], values[:, 1:])
    rng = np.random.default_rng([SEED, len(ARMS) + 1])
    records = _record(cell, 'ranked_tables', SKILLS, skill.tables)
    records += _record_judgment(cell, 'bias', SKILLS, skill.judge_bias(sources, rng))
    records += _record_judgment(cell, 'dispersion', SKILLS, skill.judge_dispersion(sources, rng))

    # y's relation on the same tables
    vectors = tables[AXES].to_numpy()  # (t, p)
    axis = AXES.index('y_relation')
    ranks = realism.rank_tables(vectors, read_draws('default', tables)).ranks[:, [axis]]  # (t, 1)
    relation = realism.Ranks(ranks=ranks).judge_bias(sources, rng)
    records += _record_judgment(cell, 'bias', ['y_relation'], relation)
    apart = judge_difference(skill.ranks, ranks, sources, rng)
    return records + _record_judgment(cell, 'skill_minus_relation', SKILLS, apart)


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    steps.add_parser('plan')
    measuring = steps.add_parser('measure')
    measuring.add_argument('--cache', type=Path, required=True, help="mixedbench's cache of its sources")
    measuring.add_argument('--large', action='store_true', help='the large tables alone')
    running = steps.add_parser('run')
    running.add_argument('arm', choices=DRAWN)
    predicting = steps.add_parser('predict')
    predicting.add_argument('--cache', type=Path, required=True, help="mixedbench's cache of its sources")
    steps.add_parser('report')
    args = parser.parse_args()
    # fmt: on

    if args.step == 'plan':
        plan()
    else:
        refuse_other_setup()
    match args.step:
        case 'measure':
            measure(args.cache, args.large)
        case 'run':
            run(args.arm)
        case 'predict':
            predict(args.cache)
        case 'report':
            report()
