"""schema.py defines a table's schema and what the schema check reads of it.

A schema is the overrides of `Scm.flat` that restate a table: its rows, each covariate's type
(with k where k is free) and y's.
The schema check asks whether the defaults draw such schemas: whether the real tables' sizes lie
within the limits of the defaults, and how far the type mix and the levels lie from drawn ones.

pipeline:
---------
a table, real or drawn
-> its schema                                              state_schema, _state_column
-> its rows, its design columns and MIX                    measure_schema, measure_real_schemas
-> the limits of the defaults' sizes it lies beyond        find_outside
the defaults
-> the measured schemas of their draws                     draw_schemas
"""

from __future__ import annotations

import json
import math
from typing import get_args

import numpy as np
import pandas as pd

from tabdgp import Scm, draw_dataset
from tabdgp.column import Column, ColumnType
from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome
from tabdgp.scm import LeveledType

# the schema check's gates, which change like a default, with an issue first
# (the content check's are realism.py's)
OUTSIDE_SHARE = 0.02  # the most real tables beyond a limit of the sizes
SCHEMA_DISTANCE = 0.1  # the most distance of an entry of MIX to the drawn schemas
SCHEMA_DRAWS = 1000  # of the defaults, for the type mix and the levels
TYPES: tuple[ColumnType, ...] = get_args(ColumnType)
# the type mix and the levels, compared with drawn schemas
MIX = [f'{type}_share' for type in TYPES] + ['levels_median', 'levels_max']


def state_schema(covariates: Covariates, outcome: Outcome | None) -> dict:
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


def draw_schemas(seed: int) -> pd.DataFrame:
    """The measured schemas of SCHEMA_DRAWS datasets of the defaults, a row per dataset."""
    scm = Scm.flat()
    drawn = []
    for index in range(SCHEMA_DRAWS):
        dataset = draw_dataset(seed, index, scm)
        drawn.append(measure_schema(state_schema(dataset.covariates, dataset.outcome)))
    return pd.DataFrame(drawn)
