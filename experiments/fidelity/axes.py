"""axes.py chooses the summary vector's axes from candidates.py's pool on real tables alone (#109).

Each real table is measured whole, in the two halves of 20 random halvings of its rows, under six
planted faults and under four harmless changes: 51 vectors on the pool's 99 axes. Across the
tables, each axis is then checked on its own: the tables that show it (support), the share at its
most common value (varies), the halves' agreement (reliability), the share of tables its family's
fault moves beyond the halves' difference (validity) and the share each harmless change moves.
Of the axes that pass all five, the most reliable stays and its twins drop (distinct).
The fitting part of mixedbench's flat sample decides, and TabArena v0.1 replicates every check.
axes.ipynb reads the report.

pipeline:
---------
plan:
-> the fitting part's tables and TabArena's but its duplicates     plan, _list_tables
-> axes-runs/setup.json, refused where one differs
run: one table per array task, refused off the setup's commit
-> the table prepared                                              run, _prepare_table,
                                                                   _load_tabarena
-> TabArena's table past flat.py's limit of cells, its rows halved  _limit_cells
-> its 51 vectors, each varied table measured as it is made        _measure_variants
   -> two disjoint halves of its rows                              halve
   -> the table with a planted fault                               plant_fault, _remove_marginal,
                                                                   _rank_apart
   -> the table under a harmless change                            change_harmlessly
   -> each varied table's columns, read as the preparation reads   _join_columns, _read_table
      a table
-> axes-runs/<task>.csv and its record axes-runs/<task>.json
collect:
-> axes-setup.json, axes-runs.jsonl and axes-vectors.csv.gz        collect
report: per population
-> the vectors as arrays                                           report, _arrange_vectors
-> support, varies, reliability, validity and the harmless
   changes, each check on its own                                  _check_axes, check_reliability,
                                                                   check_moved
-> distinct over the axes that pass all five, and each axis's
   closest kept axis                                               keep_distinct, _find_closest
-> each check's 95 % interval from resampled sources               _resample_checks
-> axes-report.csv

Run from the repository root: plan once, the tables as cluster array jobs (axes.sbatch),
then collect and report:

    uv run --group registry python experiments/fidelity/axes.py plan
    uv run --group registry python experiments/fidelity/axes.py run <task> --cache <dir> \
        --openml-cache <dir>
    uv run --group registry python experiments/fidelity/axes.py collect
    uv run --group registry python experiments/fidelity/axes.py report
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
from candidates import AXES, CODED, SHUFFLE_SEED, Axis, measure
from flat import MOST_CELLS, split_sources
from preparation import Prepared, Reason, prepare, prepare_tables
from scipy import stats

from tabdgp.column import Column, ColumnType
from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome

# =====================================================================================
# the varied tables
# =====================================================================================

# each removes one family's property from every column it concerns
Fault = Literal[
    'normal_scores', 'even_levels', 'poisson', 'shuffled_covariates', 'y_marginal', 'shuffled_y'
]
# each changes what no axis should read
Change = Literal['rows', 'columns', 'scale', 'relabel']
SCALES = (0.1, 10.0)  # the range of a continuous column's factor, drawn log-uniform
# the covariates' types each marginal fault concerns
MARGINAL_FAULTS: dict[Fault, tuple[ColumnType, ...]] = {
    'normal_scores': ('continuous',),
    'even_levels': CODED,
    'poisson': ('count',),
}


def halve(
    prepared: Prepared, rng: np.random.Generator
) -> tuple[Prepared | Reason, Prepared | Reason]:
    """Two disjoint halves of the table's rows, each in the table's row order."""
    rows = prepared.covariates.rows
    shuffled = rng.permutation(rows)  # (n,)
    columns, metadata = _join_columns(prepared)
    halves = []
    for half in [shuffled[: rows // 2], shuffled[rows // 2 :]]:
        kept = np.sort(half)
        halves += [_read_table({name: values[kept] for name, values in columns.items()}, metadata)]
    return halves[0], halves[1]


def plant_fault(prepared: Prepared, fault: Fault, rng: np.random.Generator) -> Prepared | Reason:
    """The table with the fault planted in every column it concerns."""
    columns, metadata = _join_columns(prepared)
    covariates = [name for name, column in metadata.items() if column.role == 'covariate']
    match fault:
        case 'normal_scores' | 'even_levels' | 'poisson':
            for name in covariates:
                if metadata[name].type in MARGINAL_FAULTS[fault]:
                    columns[name] = _remove_marginal(columns[name], metadata[name], rng)
        case 'shuffled_covariates':
            for name in covariates:
                columns[name] = rng.permutation(columns[name])
        # a table without y stays as it is
        case 'y_marginal' if 'y' in columns:
            columns['y'] = _remove_marginal(columns['y'], metadata['y'], rng)
        case 'shuffled_y' if 'y' in columns:
            columns['y'] = rng.permutation(columns['y'])
    return _read_table(columns, metadata)


def _remove_marginal(values: np.ndarray, column: Column, rng: np.random.Generator) -> np.ndarray:
    """A continuous column's normal scores Φ⁻¹((rank + 1/2) / n), ranks from 0,
    a count's Poisson at its mean in its ranks' order,
    or a coded one's rows in code order cut into k blocks of equal size, the first n mod k
    blocks a row larger.
    """
    rows = len(values)
    ranks = _rank_apart(values)  # (n,)
    if column.type == 'continuous':
        return stats.norm.ppf((ranks + 0.5) / rows)  # (n,)
    if column.type == 'count':
        draws = rng.poisson(values.mean(), rows)  # (n,)
        return np.sort(draws)[ranks]
    codes = np.empty(rows, dtype=np.int64)
    for level, block in enumerate(np.array_split(np.argsort(ranks), column.levels)):
        codes[block] = level
    return codes


def _rank_apart(values: np.ndarray) -> np.ndarray:
    """Each value's rank from 0, tied values in the order of the fixed shuffle of the rows."""
    rows = len(values)
    shuffle = np.random.default_rng(SHUFFLE_SEED).permutation(rows)  # (n,)
    order = shuffle[np.argsort(values[shuffle], kind='stable')]  # (n,)
    ranks = np.empty(rows, dtype=np.int64)
    ranks[order] = np.arange(rows)
    return ranks


def change_harmlessly(
    prepared: Prepared, change: Change, rng: np.random.Generator
) -> Prepared | Reason:
    """The table with the change made to every column it concerns, y's included."""
    columns, metadata = _join_columns(prepared)
    match change:
        case 'rows':
            rows = rng.permutation(prepared.covariates.rows)  # (n,)
            columns = {name: values[rows] for name, values in columns.items()}
        case 'columns':
            names = list(prepared.covariates.columns)
            order = [names[position] for position in rng.permutation(len(names))]
            if prepared.outcome is not None:
                order += ['y']
            columns = {name: columns[name] for name in order}
        case 'scale':
            for name, column in metadata.items():
                if column.type == 'continuous':
                    log_factor = rng.uniform(math.log(SCALES[0]), math.log(SCALES[1]))
                    columns[name] = columns[name] * math.exp(log_factor)
        case 'relabel':
            for name, column in metadata.items():
                if column.type == 'categorical':
                    labels = rng.permutation(column.levels)  # (k,)
                    columns[name] = labels[columns[name]]
    return _read_table(columns, metadata)


# -------------------------------------------------------------------------------------
# a varied table's columns -> the table
# -------------------------------------------------------------------------------------


def _join_columns(prepared: Prepared) -> tuple[dict[str, np.ndarray], dict[str, Column]]:
    """The covariates and y as one set of columns, y last."""
    columns = dict(prepared.covariates.columns)
    metadata = dict(prepared.covariates.metadata)
    if prepared.outcome is not None:
        columns |= prepared.outcome.columns
        metadata |= prepared.outcome.metadata
    return columns, metadata


def _read_table(columns: dict[str, np.ndarray], metadata: dict[str, Column]) -> Prepared | Reason:
    """The columns read as the preparation reads a table: a constant column dropped, y too,
    a column of two values binary, whatever its type, a coded one over its present levels
    in their order, and a table without a covariate left out by its reason.
    """
    read_columns: dict[str, np.ndarray] = {}
    read_metadata: dict[str, Column] = {}
    for name, values in columns.items():
        column = metadata[name]
        distinct, codes = np.unique(values, return_inverse=True)  # (u,), (n,)
        u = len(distinct)
        if u < 2:
            continue
        if u == 2:
            column = Column(type='binary', levels=2, role=column.role)
            values = codes
        elif column.levels is not None:
            column = Column(type=column.type, levels=u, role=column.role)
            values = codes
        read_columns[name] = values.astype(column.dtype)
        read_metadata[name] = column
    outcome = None
    if 'y' in read_columns:
        y = {'y': read_columns.pop('y')}
        outcome = Outcome(columns=y, metadata={'y': read_metadata.pop('y')})
    if not read_columns:
        return 'no covariate'
    covariates = Covariates.from_pandas(pd.DataFrame(read_columns), metadata=read_metadata)
    return Prepared(covariates=covariates, outcome=outcome)


# =====================================================================================
# the checks
# =====================================================================================
# each over the tables' vectors, one value per axis; inf is the largest value

OVERLAP = 30  # the fewest tables showing both axes of a pair, for distinct
TWINS = 0.9  # Spearman's |ρ| from which two axes are twins


def check_reliability(halves: np.ndarray) -> np.ndarray:
    """Each axis's Spearman's ρ between the halves, over the tables whose halves both show it,
    stepped up to the whole table by Spearman-Brown's 2ρ / (1 + ρ), the mean over the halvings.
    """
    _, h, _, p = halves.shape
    reliability = np.empty((h, p))
    for halving in range(h):
        for axis in range(p):
            first = halves[:, halving, 0, axis]  # (t,)
            second = halves[:, halving, 1, axis]  # (t,)
            shown = ~np.isnan(first) & ~np.isnan(second)
            rho = stats.spearmanr(first[shown], second[shown]).statistic
            reliability[halving, axis] = 2 * rho / (1 + rho)
    return reliability.mean(axis=0)


def check_moved(full: np.ndarray, moved: np.ndarray, halves: np.ndarray) -> np.ndarray:
    """Each axis's share of the tables that a fault or a change moves farther than the mean
    difference between their halves, over the tables that show the axis whole, moved and in
    some halving.
    """
    distance = _find_distance(full, moved)  # (t, p)
    differences = _find_distance(halves[:, :, 0], halves[:, :, 1])  # (t, h, p)
    halvings = np.sum(~np.isnan(differences), axis=1)  # (t, p)
    # a table no halving shows has no spread
    with np.errstate(invalid='ignore'):
        spread = np.nansum(differences, axis=1) / halvings  # (t, p)
    shown = ~np.isnan(distance) & ~np.isnan(spread)
    beyond = shown & (distance > spread)
    return beyond.sum(axis=0) / shown.sum(axis=0)


def _find_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """|first − second|, 0 where the two are equal, inf included."""
    with np.errstate(invalid='ignore'):
        distance = np.abs(first - second)
    distance[first == second] = 0.0
    return distance


def keep_distinct(
    values: pd.DataFrame,
    sizes: pd.DataFrame,
    reliability: Mapping[str, float],
    validity: Mapping[str, float],
) -> dict[str, str | None]:
    """Each axis's twin among the sizes and the axes kept before it, None for an axis kept.
    The axes come in order of reliability at two decimals, then validity, then the pool's order.
    """
    ranked = []
    for position, axis in enumerate(values.columns):
        ranked += [(-round(reliability[axis], 2), -validity[axis], position, axis)]
    kept = sizes.copy()
    twins: dict[str, str | None] = {}
    for *_, axis in sorted(ranked):
        twins[axis] = _find_twin(values[axis], kept)
        if twins[axis] is None:
            kept[axis] = values[axis]
    return twins


def _find_twin(values: pd.Series, kept: pd.DataFrame) -> str | None:
    """The kept axis that ranks the tables most like the axis, if it is its twin."""
    closest, rho = _find_closest(values, kept)
    return closest if rho >= TWINS else None


def _find_closest(values: pd.Series, kept: pd.DataFrame) -> tuple[str | None, float]:
    """The kept axis that ranks the tables most like the axis, over at least OVERLAP tables
    showing both, and its Spearman's |ρ|.
    """
    closest = None
    strongest = 0.0
    for name in kept.columns:
        shown = values.notna() & kept[name].notna()
        if shown.sum() < OVERLAP:
            continue
        rho = abs(stats.spearmanr(values[shown], kept[name][shown]).statistic)
        if rho > strongest:
            closest = name
            strongest = rho
    return closest, strongest


# =====================================================================================
# the study
# =====================================================================================

HERE = Path(__file__).parent
RUNS = HERE / 'axes-runs'  # the setup, each task's vectors and its record; ignored
SETUP = HERE / 'axes-setup.json'
RECORDS = HERE / 'axes-runs.jsonl'  # a line per task
VECTORS = HERE / 'axes-vectors.csv.gz'  # a row per measured table and variant
REPORT = HERE / 'axes-report.csv'  # a row per population and axis
SEED = 2026
HALVINGS = 20
RESAMPLES = 1000  # of the sources, for each check's 95 % interval
SUITE = 457  # TabArena v0.1 on OpenML
# TabArena's tables that repeat a table of the flat sample, by OpenML dataset id:
# matched by name, rows and width, since rows alone also pair unrelated tables
DUPLICATES = {
    46904: 'uci_291/data.csv',  # airfoil_self_noise
    46906: 'openml_46332/dataset_46332.pq',  # anneal
    46917: 'uci_165/data.csv',  # concrete_compressive_strength
    46921: 'faraway/pima',  # diabetes
    46937: 'uci_603/data.csv',  # in_vehicle_coupon_recommendation
    46961: 'uci_464/train.csv',  # superconductivity
}
Population = Literal['flat', 'tabarena']  # the fitting part decides, TabArena replicates
POPULATIONS: tuple[Population, ...] = get_args(Population)
FAULTS: tuple[Fault, ...] = get_args(Fault)
CHANGES: tuple[Change, ...] = get_args(Change)
SIZES = ['rows', 'design_columns']  # kept before any axis, so that an axis repeating one drops
# the bars of #109: an axis passes a check at or above its bar, varies strictly below it,
# a harmless change at or below it
SUPPORT = 30
VARIES = 0.5
RELIABILITY = 0.8
VALIDITY = 0.5
HARMLESS = 0.1
CHECKS = ['support', 'varies', 'reliability', 'validity', *[f'harmless_{c}' for c in CHANGES]]
BARS = {
    'support': SUPPORT,
    'varies': VARIES,
    'reliability': RELIABILITY,
    'validity': VALIDITY,
    **{f'harmless_{change}': HARMLESS for change in CHANGES},
}


def _find_fault(axis: Axis) -> Fault:
    """The fault that removes what the axis reads: its family's, by type for one column."""
    match axis.family:
        case 'one column' if axis.types == ('continuous',):
            return 'normal_scores'
        case 'one column' if axis.types == ('count',):
            return 'poisson'
        case 'one column':
            return 'even_levels'
        case 'among covariates':
            return 'shuffled_covariates'
        case 'y alone':
            return 'y_marginal'
        case 'covariates and y':
            return 'shuffled_y'


# -------------------------------------------------------------------------------------
# plan: the tables -> the setup
# -------------------------------------------------------------------------------------


def plan() -> None:
    """Writes the study's setup to axes-runs/setup.json, refusing to replace one that differs:
    a changed setup starts a new study.
    """
    setup = {
        'commit': _read_commit(),
        'versions': {package: version(package) for package in ['mixedbench', 'openml']},
        'seed': SEED,
        'halvings': HALVINGS,
        'faults': FAULTS,
        'changes': CHANGES,
        'scales': SCALES,
        'axes': list(AXES),
        'tables': _list_tables(),
    }
    # as JSON reads it back, tuples as lists
    setup = json.loads(json.dumps(setup))
    path = RUNS / 'setup.json'
    if path.exists() and json.loads(path.read_text()) != setup:
        raise RuntimeError(f'{path} holds another setup: move it aside to start a new study')
    RUNS.mkdir(exist_ok=True)
    path.write_text(json.dumps(setup, indent=1))


def _read_commit() -> str:
    """The commit the code runs at, refused where a tracked file differs from it."""
    changed = subprocess.run(
        ['git', 'status', '--porcelain', '--untracked-files=no'],
        capture_output=True,
        text=True,
        check=True,
    )
    if changed.stdout:
        raise RuntimeError(f'the code differs from its commit:\n{changed.stdout}')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    return head.stdout.strip()


def _list_tables() -> list[dict]:
    """The fitting part's tables of the flat sample by position, then TabArena's by task, its
    duplicates left out. Each TabArena table is a source of its own.
    """
    # the dependency group `registry`, which only the study's steps need
    import openml
    from mixedbench import registry
    from mixedbench.registry.row import read_csv

    parts = split_sources()
    flat = read_csv(registry.path('flat.csv'))
    tables = []
    for position, row in enumerate(flat.to_dict('records')):
        if parts[row['source']] == 'fitting':
            tables += [{'population': 'flat', 'key': position, 'source': row['source']}]
    for task_id in openml.study.get_suite(SUITE).tasks:
        task = openml.tasks.get_task(task_id, download_data=False, download_qualities=False)
        if task.dataset_id in DUPLICATES:
            continue
        dataset = openml.datasets.get_dataset(task.dataset_id, download_data=False)
        tables += [{'population': 'tabarena', 'key': task_id, 'source': dataset.name}]
    return tables


# -------------------------------------------------------------------------------------
# run: a table -> its 51 vectors and its record
# -------------------------------------------------------------------------------------


def run(task: int, cache: Path, openml_cache: Path) -> None:
    """Writes one table's vectors and its record into axes-runs/, refused off the setup's commit."""
    setup = json.loads((RUNS / 'setup.json').read_text())
    commit = _read_commit()
    if commit != setup['commit']:
        raise RuntimeError(f'the setup ran at {setup["commit"]}, the code is at {commit}')
    table = setup['tables'][task]
    start = time.time()
    prepared = _prepare_table(table, cache, openml_cache)
    record = {'task': task, **table, 'commit': commit}
    # a reason in place of the prepared table leaves it out
    if isinstance(prepared, str):
        record['status'] = prepared
    else:
        record['rows_whole'] = prepared.covariates.rows
        # TabArena only replicates, so its tables past flat.py's limit are measured on a subset
        if table['population'] == 'tabarena':
            prepared = _limit_cells(prepared, _seed_generator(table, 'subset', 0))
        vectors = _measure_variants(prepared, table)
        vectors.to_csv(RUNS / f'{task}.csv', index=False)
        record |= {'status': 'measured', 'rows': prepared.covariates.rows}
    record['seconds'] = round(time.time() - start, 1)
    # the record last, so that a task without one has to run again
    (RUNS / f'{task}.json').write_text(json.dumps(record))


def _prepare_table(table: dict, cache: Path, openml_cache: Path) -> Prepared | Reason:
    if table['population'] == 'tabarena':
        return _load_tabarena(table['key'], openml_cache)
    [(_, _, prepared)] = prepare_tables(cache, positions=[table['key']])
    return prepared


def _load_tabarena(task_id: int, openml_cache: Path) -> Prepared | Reason:
    """A TabArena task's table without OpenML's string columns, its target as y."""
    import openml

    openml.config.set_root_cache_directory(openml_cache)
    task = openml.tasks.get_task(task_id, download_data=False, download_qualities=False)
    dataset = openml.datasets.get_dataset(task.dataset_id, download_data=True)
    table, *_ = dataset.get_data(dataset_format='dataframe')
    strings = [
        feature.name for feature in dataset.features.values() if feature.data_type == 'string'
    ]
    table = table.drop(columns=strings)
    # a class y of two levels is read as binary
    response_type = 'continuous' if task.task_type == 'Supervised Regression' else 'categorical'
    return prepare(table, task.target_name, response_type)


def _limit_cells(prepared: Prepared, rng: np.random.Generator) -> Prepared:
    """The table's rows halved at random until its rows times design columns are within
    MOST_CELLS, each half read as the preparation reads a table.
    """
    while prepared.covariates.rows * _count_design_columns(prepared) > MOST_CELLS:
        prepared, _ = halve(prepared, rng)
    return prepared


def _count_design_columns(prepared: Prepared) -> int:
    return sum(column.design_columns for column in prepared.covariates.metadata.values())


def _measure_variants(prepared: Prepared, table: dict) -> pd.DataFrame:
    """The table's vectors whole, in each halving's two halves, under each fault and under each
    change, with each variant's sizes. Each varied table is measured as it is made.
    """
    records = [_measure_variant('table', prepared)]
    for halving in range(HALVINGS):
        halves = halve(prepared, _seed_generator(table, 'halving', halving))
        for side, half in enumerate(halves):
            records += [_measure_variant(f'half_{halving}_{side}', half)]
    for index, fault in enumerate(FAULTS):
        faulted = plant_fault(prepared, fault, _seed_generator(table, 'fault', index))
        records += [_measure_variant(f'fault_{fault}', faulted)]
    for index, change in enumerate(CHANGES):
        changed = change_harmlessly(prepared, change, _seed_generator(table, 'change', index))
        records += [_measure_variant(f'change_{change}', changed)]
    return pd.DataFrame(records)


def _seed_generator(table: dict, step: str, index: int) -> np.random.Generator:
    """The generator of one step of one table, the same however the tables are sharded."""
    steps = ['halving', 'fault', 'change', 'subset']
    population = POPULATIONS.index(table['population'])
    return np.random.default_rng([SEED, population, table['key'], steps.index(step), index])


def _measure_variant(variant: str, prepared: Prepared | Reason) -> dict:
    # a varied table the preparation leaves out shows no axis
    if isinstance(prepared, str):
        vector = np.full(len(AXES), math.nan)
        sizes = {'rows': math.nan, 'design_columns': math.nan}
    else:
        covariates = prepared.covariates
        vector = measure(covariates, prepared.outcome)  # (p,)
        sizes = {'rows': covariates.rows, 'design_columns': _count_design_columns(prepared)}
    return {'variant': variant, **sizes, **dict(zip(AXES, vector.tolist()))}


# -------------------------------------------------------------------------------------
# collect: the records and vectors -> the tracked files
# -------------------------------------------------------------------------------------


def collect() -> None:
    """Writes the setup, every task's record and every measured table's vectors to the tracked
    files, and prints the tasks without a record, for a resubmission.
    """
    setup = json.loads((RUNS / 'setup.json').read_text())
    SETUP.write_text(json.dumps(setup, indent=1))
    records = []
    vectors = []
    missing = []
    for task in range(len(setup['tables'])):
        path = RUNS / f'{task}.json'
        if not path.exists():
            missing += [task]
            continue
        record = json.loads(path.read_text())
        records += [json.dumps(record) + '\n']
        if record['status'] == 'measured':
            vectors += [pd.read_csv(RUNS / f'{task}.csv').assign(task=task)]
    RECORDS.write_text(''.join(records))
    collected = pd.concat(vectors, ignore_index=True)
    columns = ['task', 'variant', *SIZES, *AXES]
    collected[columns].to_csv(VECTORS, index=False)
    if missing:
        print(f'{len(missing)} tasks without a record: {",".join(map(str, missing))}')


# -------------------------------------------------------------------------------------
# report: the vectors -> each axis's checks and verdict per population
# -------------------------------------------------------------------------------------


def report() -> None:
    """Writes each axis's checks, intervals and verdict per population to axes-report.csv."""
    setup = json.loads(SETUP.read_text())
    tables = pd.DataFrame(setup['tables'])
    vectors = pd.read_csv(VECTORS)
    reported = []
    for population in POPULATIONS:
        tasks = tables.index[tables['population'] == population]
        own = vectors[vectors['task'].isin(tasks)]
        arrays = _arrange_vectors(own)
        sources = tables.loc[arrays['tasks'], 'source'].to_numpy()  # (t,)
        reported += [_report_population(arrays, sources).assign(population=population)]
    columns = ['population', 'axis', 'family']
    table = pd.concat(reported, ignore_index=True)
    table = table[columns + [column for column in table.columns if column not in columns]]
    table.to_csv(REPORT, index=False)


def _arrange_vectors(vectors: pd.DataFrame) -> dict[str, np.ndarray]:
    """The measured tables' vectors as arrays, the tables in task order."""
    indexed = vectors.set_index(['variant', 'task']).sort_index()
    tasks = np.sort(vectors['task'].unique())  # (t,)

    def read(variant: str, columns: list[str]) -> np.ndarray:
        return indexed.loc[variant].loc[tasks, columns].to_numpy(dtype=np.float64)

    halves = [[read(f'half_{h}_{side}', list(AXES)) for side in range(2)] for h in range(HALVINGS)]
    return {
        'tasks': tasks,
        'full': read('table', list(AXES)),  # (t, p)
        'sizes': read('table', SIZES),  # (t, 2)
        'halves': np.array(halves).transpose(2, 0, 1, 3),  # (t, h, 2, p)
        'faults': np.stack([read(f'fault_{f}', list(AXES)) for f in FAULTS], axis=1),  # (t, f, p)
        'changes': np.stack([read(f'change_{c}', list(AXES)) for c in CHANGES], axis=1),
    }


def _report_population(arrays: dict[str, np.ndarray], sources: np.ndarray) -> pd.DataFrame:
    """Each axis's checks with their intervals, the cross check under every fault, the checks it
    failed, and for the axes that pass them all its closest kept axis and whether it stays.
    """
    names = list(AXES)
    checked = _check_axes(arrays)
    resampled = _resample_checks(arrays, sources)
    passed = np.ones(len(names), dtype=bool)
    failed = [[] for _ in names]
    for check in CHECKS:
        values = checked[check]
        match check:
            case 'varies':
                passes = values < BARS[check]
            case _ if check.startswith('harmless'):
                passes = values <= BARS[check]
            case _:
                passes = values >= BARS[check]
        passed &= passes
        for position in np.flatnonzero(~passes):
            failed[position] += [check]
    report = pd.DataFrame({'axis': names, 'family': [AXES[name].family for name in names]})
    for check in CHECKS:
        low, high = np.percentile(resampled[check], [2.5, 97.5], axis=0)
        bar = BARS[check]
        report[check] = checked[check]
        report[f'{check}_low'] = low
        report[f'{check}_high'] = high
        report[f'{check}_near'] = (low <= bar) & (bar <= high)
    for index, fault in enumerate(FAULTS):
        report[f'moved_{fault}'] = check_moved(
            arrays['full'], arrays['faults'][:, index], arrays['halves']
        )
    report['failed'] = [';'.join(checks) for checks in failed]
    report = report.join(_report_distinct(arrays, passed, checked))
    return report


def _check_axes(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each of the five checks' values per axis, each run on its own."""
    full = arrays['full']  # (t, p)
    halves = arrays['halves']
    p = full.shape[1]
    # each axis read under its own fault
    faults = [FAULTS.index(_find_fault(AXES[name])) for name in AXES]
    faulted = arrays['faults'][:, faults, np.arange(p)]  # (t, p)
    shown = ~np.isnan(full)
    checked = {
        'support': shown.sum(axis=0).astype(np.float64),
        'varies': np.array([_find_mode_share(full[shown[:, axis], axis]) for axis in range(p)]),
        'reliability': check_reliability(halves),
        'validity': check_moved(full, faulted, halves),
    }
    for index, change in enumerate(CHANGES):
        checked[f'harmless_{change}'] = check_moved(full, arrays['changes'][:, index], halves)
    return checked


def _find_mode_share(values: np.ndarray) -> float:
    """The share of the values at the most common one, NaN without a value."""
    if len(values) == 0:
        return math.nan
    _, counts = np.unique(values, return_counts=True)
    return float(counts.max() / len(values))


def _resample_checks(arrays: dict[str, np.ndarray], sources: np.ndarray) -> dict[str, np.ndarray]:
    """The five checks over RESAMPLES draws of the sources with replacement, each source with all
    its tables.
    """
    rng = np.random.default_rng(SEED)
    distinct = np.unique(sources)
    rows = {source: np.flatnonzero(sources == source) for source in distinct}
    resampled = {check: [] for check in CHECKS}
    for _ in range(RESAMPLES):
        drawn = rng.choice(distinct, size=len(distinct))
        tables = np.concatenate([rows[source] for source in drawn])  # (t',)
        arrays_drawn = {
            name: arrays[name][tables] for name in ['full', 'halves', 'faults', 'changes']
        }
        checked = _check_axes(arrays_drawn)
        for check in CHECKS:
            resampled[check] += [checked[check]]
    return {check: np.array(values) for check, values in resampled.items()}  # (b, p) each


def _report_distinct(
    arrays: dict[str, np.ndarray], passed: np.ndarray, checked: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Distinct over the axes that pass the five checks: each one's twin or None, whether it
    stays, its closest kept axis and their Spearman's |ρ|.
    """
    names = list(AXES)
    values = pd.DataFrame(arrays['full'], columns=names)
    sizes = pd.DataFrame(arrays['sizes'], columns=SIZES)
    survivors = [name for name, keep in zip(names, passed) if keep]
    reliability = dict(zip(names, checked['reliability']))
    validity = dict(zip(names, checked['validity']))
    twins = keep_distinct(values[survivors], sizes, reliability, validity)
    kept = [name for name in survivors if twins[name] is None]
    others = pd.concat([sizes, values[kept]], axis=1)
    distinct = pd.DataFrame(index=names, columns=['twin', 'kept', 'closest', 'closest_rho'])
    for name in survivors:
        closest, rho = _find_closest(values[name], others.drop(columns=name, errors='ignore'))
        distinct.loc[name] = [twins[name], twins[name] is None, closest, rho]
    distinct['kept'] = distinct['kept'].fillna(False)
    return distinct.reset_index(drop=True)


# =====================================================================================
# main
# =====================================================================================

if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('plan', help='the setup of the study, refused where one differs')
    run_parser = commands.add_parser('run', help="one table's vectors and record")
    run_parser.add_argument('task', type=int, help="the table's 0-based index in the setup")
    run_parser.add_argument('--cache', type=Path, required=True, help="mixedbench's cache")
    run_parser.add_argument('--openml-cache', type=Path, required=True, help="openml's cache")
    commands.add_parser('collect', help='every record and vector into the tracked files')
    commands.add_parser('report', help="each axis's checks and verdict per population")
    arguments = parser.parse_args()
    # fmt: on
    match arguments.command:
        case 'plan':
            plan()
        case 'run':
            run(arguments.task, arguments.cache, arguments.openml_cache)
        case 'collect':
            collect()
        case 'report':
            report()
