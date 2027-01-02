"""The outcome module's seams: what an Outcome guarantees on its own,
and from_pandas, a table's outcome read by its declared metadata.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from tabdgp.column import Column
from tabdgp.outcome import Outcome
from tests.fixtures.build import Y

# a continuous y, a count and a binary column, each in its type's dtype
COUNT = Column(type='count', role='outcome')
BINARY = Column(type='binary', levels=2, role='outcome')
WRITTEN = {
    'columns': {
        'y': np.zeros(4, dtype=np.float32),
        'count': np.zeros(4, dtype=np.int64),
        'binary': np.zeros(4, dtype=np.int64),
    },
    'metadata': {'y': Y, 'count': COUNT, 'binary': BINARY},
}


def test_an_outcome_that_meets_every_check_constructs() -> None:
    """The control for the checks below."""
    Outcome(**WRITTEN)


def _written(**arrays: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """WRITTEN's columns with these arrays in place of its own."""
    return {'columns': WRITTEN['columns'] | arrays}


COVARIATE_Y = Column(type='continuous')
MISWRITTEN = [
    pytest.param(
        _written(count=np.zeros(3, dtype=np.int64)), 'length', id='a column one row short'
    ),
    pytest.param(_written(y=np.zeros(4)), 'float32', id='a continuous column in float64'),
    pytest.param(_written(count=np.zeros(4, dtype=np.float32)), 'int64', id='a count in float32'),
    pytest.param(_written(binary=np.zeros(4, dtype=np.int32)), 'int64', id='codes in int32'),
    pytest.param(
        {'metadata': {'y': Y, 'count': COUNT}}, 'metadata', id='a column without metadata'
    ),
    pytest.param(
        {'metadata': WRITTEN['metadata'] | {'y': COVARIATE_Y}},
        'role',
        id='a column of another role',
    ),
]


@pytest.mark.parametrize(('change', 'match'), MISWRITTEN)
def test_an_outcome_refuses_two_lengths_a_dtype_other_than_its_types_a_name_without_metadata_or_another_role(
    change: dict, match: str
) -> None:
    """A consumer stacks the outcome's columns at the rows by their type's dtype,
    looks each up by name, and finds the outcome by its role.
    """
    with pytest.raises(ValidationError, match=match):
        Outcome(**WRITTEN | change)


# five rows: one covariate, then an outcome column of each type
TABLE = pd.DataFrame(
    {
        'x0': [0.3, 0.1, 0.4, 0.2, 0.5],
        'score': [1, 2, 4, 8, 16],
        'visits': [3.0, 0.0, 7.0, 0.0, 1.0],
        'passed': ['yes', 'no', 'no', 'yes', 'no'],
        'track': ['c', 'a', 'b', 'a', 'c'],
        'grade': pd.Categorical(['mid', 'low', 'high', 'mid', 'low'], ['low', 'mid', 'high']),
    }
)
METADATA = {
    'x0': Column(type='continuous'),
    'score': Y,
    'visits': COUNT,
    'passed': BINARY,
    'track': Column(type='categorical', levels=3, role='outcome'),
    'grade': Column(type='ordered', levels=3, role='outcome'),
}


def test_from_pandas_reads_the_outcome_columns_alone_each_by_its_declared_type() -> None:
    """One table and its metadata serve both readers, so this one leaves the covariates out.
    The codes follow the sorted labels, or a categorical's own order.
    """
    outcome = Outcome.from_pandas(TABLE, METADATA)
    assert {name: values.tolist() for name, values in outcome.columns.items()} == {
        'score': [1.0, 2.0, 4.0, 8.0, 16.0],
        'visits': [3, 0, 7, 0, 1],
        'passed': [1, 0, 0, 1, 0],
        'track': [2, 0, 1, 0, 2],
        'grade': [1, 0, 2, 1, 0],
    }


# the visits' values in place of TABLE's, and what the refusal names
UNREADABLE = [
    pytest.param([3.0, None, 7.0, 0.0, 1.0], 'visits has a missing value', id='a missing value'),
    pytest.param([5.0] * 5, 'visits takes one value only: drop it', id='a constant'),
    pytest.param([3.0, 0.5, 7.0, 0.0, 1.0], 'visits.*fraction', id='a count with a fraction'),
]


@pytest.mark.parametrize(('values', 'match'), UNREADABLE)
def test_from_pandas_refuses_an_outcome_column_it_cannot_read_naming_it(
    values: list, match: str
) -> None:
    """A constant y has no skewness and relates to no covariate, so it is refused like a
    constant covariate, although a model may draw one.
    """
    with pytest.raises(ValueError, match=match):
        Outcome.from_pandas(TABLE.assign(visits=values), METADATA)


# the grade's metadata in place of METADATA's (None drops it), and what the refusal names
CONTRADICTED = [
    pytest.param(
        Column(type='ordered', levels=4, role='outcome'),
        'grade has 3 distinct values, its metadata 4 levels',
        id='a level no row has',
    ),
    pytest.param(None, 'the table has the columns .*grade', id='a column without metadata'),
]


@pytest.mark.parametrize(('column', 'match'), CONTRADICTED)
def test_from_pandas_refuses_a_metadata_the_outcome_contradicts(
    column: Column | None, match: str
) -> None:
    """A column without metadata would otherwise be left out like a covariate, without a word."""
    metadata = dict(METADATA)
    if column is None:
        del metadata['grade']
    else:
        metadata['grade'] = column
    with pytest.raises(ValueError, match=match):
        Outcome.from_pandas(TABLE, metadata)


def test_from_pandas_refuses_metadata_without_an_outcome() -> None:
    """A dataset drawn under `outcome_source='none'` has such metadata.
    An Outcome without columns would fail only later, where y is looked up.
    """
    covariate = {'x0': METADATA['x0']}
    with pytest.raises(ValueError, match='no column the role outcome'):
        Outcome.from_pandas(TABLE[['x0']], covariate)
