"""preparation.py prepares a real table for its measure: its covariates and y,
or the reason it is left out.

A real table arrives as its source stores it: with row labels, constant columns, missing
values and a response among its columns. `Covariates.from_pandas` refuses most of these,
so the columns and rows it cannot read are dropped first.
Each rule was read off mixedbench 1.0.15's flat sample (#93). A column of whole numbers
that the table's documentation declares a count or an ordered scale takes that type (#109).

pipeline:
---------
mixedbench's flat sample
-> each table, its declared missing codes read as missing      prepare_tables
a table, its response, the type mixedbench read for it and the types it declares
-> string names, a blank label as a missing value              _blank_to_missing
-> without the covariates missing in most rows                 _drop_sparse
-> without the constant columns and the row labels             _drop_uninformative
-> its complete rows, the columns checked once more
-> y in its type, its levels read off its values               _read_outcome
-> the covariates, each type inferred                          _cast_labels, Covariates.from_pandas
-> each declared covariate in its declared type                _declare_types
-> the prepared table, or the reason it is left out            prepare
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from tabdgp.column import Column, ColumnType
from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome
from tabdgp.scm import LeveledType

# =====================================================================================
# the prepared table
# =====================================================================================

ResponseType = Literal['continuous', 'count', 'binomial', 'binary', 'ordinal', 'categorical']
Reason = Literal['no complete row', 'no covariate']
# the types mixedbench declares for a column of whole numbers, which its dtype cannot tell
DeclaredType = Literal['count', 'ordered']
# y's column type by the type mixedbench read:
# tabdgp has no binomial column, so its successes enter as a count
OUTCOME_TYPES: dict[ResponseType, ColumnType] = {
    'continuous': 'continuous',
    'count': 'count',
    'binomial': 'count',
    'binary': 'binary',
    'ordinal': 'ordered',
    'categorical': 'categorical',
}
# a covariate missing in a larger share of the rows is dropped before the rows are:
# a column that is mostly missing costs more rows than it tells
MOSTLY_MISSING = 0.5


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Prepared:
    """A real table as its measure reads it."""

    covariates: Covariates
    outcome: Outcome | None  # None without a response, or with a constant one


# =====================================================================================
# the preparation
# =====================================================================================


def prepare(
    table: pd.DataFrame,
    response: str | None,
    response_type: ResponseType | None,
    declared: Mapping[str, DeclaredType] = {},
) -> Prepared | Reason:
    """The table's covariates and y, or the reason the rules leave it without rows or covariates."""
    table = table.rename(columns=str)
    table = _blank_to_missing(table)
    table = _drop_sparse(table, response)
    # before the rows, so that a row label's missing value costs no row
    table = _drop_uninformative(table, response)
    table = table.dropna()
    if len(table) == 0:
        return 'no complete row'
    # again, since a column may be constant over the rows that are left
    table = _drop_uninformative(table, response)

    outcome = None
    if response is not None:
        outcome = _read_outcome(table[response], response_type)
        table = table.drop(columns=response)
    if table.shape[1] == 0:
        return 'no covariate'
    table = _cast_labels(table)
    # y names the outcome
    renamed = {'y': 'y_covariate'}
    table = table.rename(columns=renamed)
    declared = {renamed.get(name, name): type for name, type in declared.items()}
    table = table.reset_index(drop=True)
    covariates = Covariates.from_pandas(table, factors=[])
    metadata = _declare_types(table, covariates.metadata, declared)
    if metadata != covariates.metadata:
        covariates = Covariates.from_pandas(table, metadata=metadata)
    return Prepared(covariates=covariates, outcome=outcome)


# -------------------------------------------------------------------------------------
# a table -> its readable columns and complete rows
# -------------------------------------------------------------------------------------


def _is_label(values: pd.Series) -> bool:
    """Whether a column holds labels: a factor, strings or objects."""
    dtype = values.dtype
    factor = isinstance(dtype, pd.CategoricalDtype)
    return factor or pd.api.types.is_string_dtype(dtype) or dtype == object


def _blank_to_missing(table: pd.DataFrame) -> pd.DataFrame:
    """A label of whitespace alone read as a missing value (R's factor level '')."""
    cleaned = {}
    for name in table.columns:
        values = table[name]
        if not _is_label(values):
            continue
        if isinstance(values.dtype, pd.CategoricalDtype):
            blank = [level for level in values.cat.categories if not str(level).strip()]
            cleaned[name] = values.cat.remove_categories(blank)
        else:
            blank = values.astype(str).str.strip() == ''
            cleaned[name] = values.mask(blank)
    return table.assign(**cleaned)


def _drop_sparse(table: pd.DataFrame, response: str | None) -> pd.DataFrame:
    """The table without the covariates that are missing in most rows. The response stays."""
    kept = []
    for name in table.columns:
        missing_share = table[name].isna().mean()
        if name == response or missing_share <= MOSTLY_MISSING:
            kept.append(name)
    return table[kept]


def _drop_uninformative(table: pd.DataFrame, response: str | None) -> pd.DataFrame:
    """The table without its constant covariates and its row labels
    (a label column whose levels have fewer than two rows on average: a name, a word, a date).
    """
    kept = []
    for name in table.columns:
        present = table[name].dropna()
        distinct = _count_distinct(present)
        constant = distinct < 2
        row_label = _is_label(present) and distinct > len(present) / 2
        if name == response or not (constant or row_label):
            kept.append(name)
    return table[kept]


def _count_distinct(values: pd.Series) -> int:
    """A column's distinct values, numbers counted in float32, as the covariates store them."""
    dtype = values.dtype
    if pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype):
        stored = values.to_numpy(dtype=np.float32)  # (n,)
        return len(np.unique(stored))
    return values.nunique()


def _cast_labels(table: pd.DataFrame) -> pd.DataFrame:
    """An object column without strings (a date per row) cast to its labels."""
    labels = {}
    for name in table.columns:
        values = table[name]
        if values.dtype == object and not pd.api.types.is_string_dtype(values):
            labels[name] = values.astype(str)
    return table.assign(**labels)


def _declare_types(
    table: pd.DataFrame, inferred: dict[str, Column], declared: Mapping[str, DeclaredType]
) -> dict[str, Column]:
    """The inferred metadata with each declared covariate in its declared type,
    an ordered one with its present values as levels.
    """
    metadata = dict(inferred)
    for name, type in declared.items():
        if name not in inferred:  # dropped, or the response
            continue
        # two values make a column binary whatever its type, as the inference reads one
        if inferred[name].type == 'binary':
            continue
        if type == 'count':
            metadata[name] = Column(type='count')
        else:
            metadata[name] = Column(type='ordered', levels=table[name].nunique())
    return metadata


# -------------------------------------------------------------------------------------
# the response -> y
# -------------------------------------------------------------------------------------


def _read_outcome(values: pd.Series, response_type: ResponseType) -> Outcome | None:
    """y in the column type of its response type, binary at two values, None if constant."""
    type = OUTCOME_TYPES[response_type]
    # a number as y stores it, so that its levels are counted on the stored values
    if type == 'continuous':
        stored = values.to_numpy(dtype=np.float32)  # (n,)
    elif type == 'count':
        stored = values.to_numpy(dtype=np.int64)  # (n,)
        if (stored != values.to_numpy()).any():
            raise ValueError(f'the count response {values.name} holds a fraction')
    else:
        stored = values
    # the codes follow the sorted values, or a factor's own order
    codes, levels = pd.factorize(stored, sort=True)  # (n,), (k,)
    k = len(levels)
    if k < 2:
        return None
    if k == 2:
        column = Column(type='binary', levels=2, role='outcome')
    elif type in get_args(LeveledType):
        column = Column(type=type, levels=k, role='outcome')
    else:
        column = Column(type=type, role='outcome')
    y = stored if column.levels is None else codes.astype(column.dtype)
    return Outcome(columns={'y': y}, metadata={'y': column})


# =====================================================================================
# the flat sample
# =====================================================================================


def prepare_tables(
    cache: Path, positions: Collection[int] | None = None
) -> Iterator[tuple[int, dict, Prepared | Reason]]:
    """Each table of mixedbench's flat sample, or each at the given positions: its position,
    its row with the response's type, and the table prepared with the types and missing codes
    its documentation declares.
    """
    # mixedbench is the dependency group `registry`, which only the measure steps need,
    # so that the tests import this module without it
    from mixedbench import registry
    from mixedbench.datasets import Loader
    from mixedbench.registry.row import read_csv

    loader = Loader(cache)
    sources = registry.sources()
    flat = read_csv(registry.path('flat.csv'))
    responses = read_csv(registry.path('flat_response_statistics.csv'))
    response_types = {}
    for response in responses.to_dict('records'):
        response_types[response['source'], response['object']] = response['response_type']
    # no declaration names a response, so each holds for a covariate
    types = {}
    codes = {}
    for declaration in read_csv(registry.path('flat_types.csv')).to_dict('records'):
        key = (declaration['source'], declaration['object'])
        types.setdefault(key, {})[declaration['column']] = declaration['type']
        if declaration['missing']:
            codes.setdefault(key, {})[declaration['column']] = tuple(
                declaration['missing'].split(';')
            )
    for position, row in enumerate(flat.to_dict('records')):
        if positions is not None and position not in positions:
            continue
        key = (row['source'], row['object'])
        table = loader.load(sources[row['source']], row['object'], missing=codes.get(key, {}))
        declared = types.get(key, {})
        # a table without a documented model names no response
        if row['response'] == 'none':
            row['response_type'] = ''
            prepared = prepare(table, None, None, declared)
        else:
            row['response_type'] = response_types[key]
            prepared = prepare(table, row['response'], row['response_type'], declared)
        yield position, row, prepared
