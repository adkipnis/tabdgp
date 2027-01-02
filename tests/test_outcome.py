"""The outcome module's seam: what an Outcome guarantees on its own."""

from __future__ import annotations

import numpy as np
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
