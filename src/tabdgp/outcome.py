"""outcome.py defines the outcome of a table, i.e. the columns that the SCM or a model writes for
given covariates (e.g. y).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from tabdgp.column import Column
from tabdgp.covariates import (
    check_names,
    check_same_length,
    check_values,
    read_values,
    validate_metadata,
)


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Outcome:
    """The columns a model writes and their metadata (a model's subclass adds its ground truth)."""

    columns: dict[str, np.ndarray]  # (n,) each, in its type's dtype
    metadata: dict[str, Column]

    def __post_init__(self) -> None:
        # check that each column has its metadata, the role outcome, the correct dtype,
        # and the same length
        check_names(self.columns, self.metadata)
        for name, column in self.metadata.items():
            if column.role != 'outcome':
                raise ValueError(f'{name} has the role {column.role}, not outcome')
            dtype = self.columns[name].dtype
            if dtype != column.dtype:
                raise ValueError(
                    f'the {column.type} column {name} is {dtype}, not {column.dtype.__name__}'
                )
        check_same_length(list(self.columns.values()), 'the outcome')

    @classmethod
    def from_pandas(
        cls, table: pd.DataFrame, metadata: dict[str, Column | dict[str, Any]]
    ) -> Outcome:
        """The outcome of a supplied table, each column with the role outcome read by its metadata
        and checked against it.
        """
        declared = validate_metadata(table, metadata)
        written = {name: column for name, column in declared.items() if column.role == 'outcome'}
        if not written:
            raise ValueError('the metadata gives no column the role outcome')
        check_values(table[list(written)])
        columns = {name: read_values(table[name], column) for name, column in written.items()}
        return cls(columns=columns, metadata=written)
