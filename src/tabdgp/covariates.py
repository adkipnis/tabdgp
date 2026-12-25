"""covariates.py has utility functions to prepare covariates for a model-based outcome.

The covariates are the observed columns, the grouping, and their metadata.
If available, the SCM's z-scored outcome node values are also included.
Alternatively, this module can also take a ready external tabular dataset.

pipeline:
---------
a table, its grouping factors or metadata
-> every observed column, a value in each row               _check_values
-> the metadata, either declared by Column                  _validate_metadata
   or inferred: from their codes and dtype                  _infer_metadata
-> the factors' codes (checked against levels and nesting)  _read_grouping
-> each covariate's values in its type's dtype              _read_values
-> the covariates                                           Covariates.from_pandas

the covariates
-> the design matrix, the intercept first                   Covariates.to_design
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ConfigDict, TypeAdapter
from pydantic.dataclasses import dataclass as pydantic_dataclass

from tabdgp.column import Column, Grouping

# =====================================================================================
# the checks
# =====================================================================================


def check_same_length(arrays: list[np.ndarray | None], of: str) -> None:
    lengths: set[int] = {len(array) for array in arrays if array is not None}
    if len(lengths) > 1:
        raise ValueError(f'the arrays of {of} have the lengths {sorted(lengths)}, not one')


def check_names(columns: dict[str, np.ndarray], metadata: dict[str, Column]) -> None:
    if columns.keys() != metadata.keys():
        raise ValueError(f'the columns {list(columns)} have metadata {list(metadata)}')


# =====================================================================================
# what a model reads
# =====================================================================================


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Design:
    """The design matrix: the covariates coded for a linear predictor, the intercept first."""

    matrix: np.ndarray  # (n, d)
    names: list[str]  # the terms: 'intercept', then each covariate's
    positions: dict[str, list[int]]  # each covariate's columns of the matrix
    means: dict[str, float]  # per column (continuous or count)
    sds: dict[str, float]  # per column population sd over the n rows


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Covariates:
    """The observed columns a model reads: the grouping factors' codes and the covariates."""

    columns: dict[str, np.ndarray]  # (n,) each
    metadata: dict[str, Column]
    grouping: Grouping
    y_score: np.ndarray | None  # (n,) float32, None for a table without an SCM

    def __post_init__(self) -> None:
        # check that every array has one length, each column its metadata, and none a reserved name
        check_same_length([*self.columns.values(), self.y_score], 'the covariates')
        check_names(self.columns, self.metadata)
        for name in self.columns:
            match name:
                case 'y' | 'intercept' | 'fixed':
                    raise ValueError(
                        f'a column cannot be named {name!r}, a name the outcome uses: rename it'
                    )

    @property
    def rows(self) -> int:
        """n, the number of observations."""
        # a flat draw without covariates (an intercept-only GLM) has only the score
        for array in [*self.columns.values(), self.y_score]:
            if array is not None:
                return len(array)
        raise ValueError('covariates without a column or a score have no rows')

    def to_design(self) -> Design:
        """The design matrix of the covariates (in their order, after the intercept)."""
        names = ['intercept']
        coded = [np.ones(self.rows)]  # (n,) each
        positions: dict[str, list[int]] = {}
        means: dict[str, float] = {}
        sds: dict[str, float] = {}
        for name, column in self.metadata.items():
            # a grouping factor is left out by role
            if column.role != 'covariate':
                continue
            start = len(names)
            values = self.columns[name].astype(np.float64)  # (n,)
            if column.type in ['continuous', 'count']:
                means[name] = float(values.mean())
                sds[name] = float(values.std())  # the population sd, over the n rows
                names.append(name)
                coded.append((values - means[name]) / sds[name])
            elif column.type == 'binary':
                names.append(name)
                coded.append(values)
            else:
                # k − 1 dummies, the first level in the codes' order dropped
                for level in range(1, column.levels):
                    names.append(f'{name}={level}')
                    coded.append((values == level).astype(np.float64))
            positions[name] = list(range(start, len(names)))
        matrix = np.stack(coded, axis=1)  # (n, d)
        return Design(matrix=matrix, names=names, positions=positions, means=means, sds=sds)

    @classmethod
    def from_pandas(
        cls,
        table: pd.DataFrame,
        factors: list[str] | None = None,
        metadata: dict[str, Column | dict[str, Any]] | None = None,
    ) -> Covariates:
        """The covariates of a supplied table, each column read by its metadata and checked against it."""
        if (factors is None) == (metadata is None):
            raise ValueError('name the grouping factors to infer the metadata, or declare it')
        if metadata is None:
            cls._check_values(table)
            metadata = cls._infer_metadata(table, factors)
        else:
            metadata = cls._validate_metadata(table, metadata)
            observed = [name for name, column in metadata.items() if column.role != 'outcome']
            cls._check_values(table[observed])
        grouping = cls._read_grouping(table, metadata)
        columns = dict(grouping.codes)
        for name, column in metadata.items():
            if column.role == 'covariate':
                columns[name] = cls._read_values(table[name], column)
        observed_metadata = {name: metadata[name] for name in columns}
        return cls(columns=columns, metadata=observed_metadata, grouping=grouping, y_score=None)

    @classmethod
    def _validate_metadata(
        cls, table: pd.DataFrame, metadata: dict[str, Column | dict[str, Any]]
    ) -> dict[str, Column]:
        """The declared metadata as Columns (one per column)."""
        declared = TypeAdapter(dict[str, Column]).validate_python(metadata)
        if declared.keys() != set(table.columns):
            raise ValueError(
                f'the table has the columns {list(table.columns)}, the metadata {list(declared)}'
            )
        return declared

    @staticmethod
    def _check_values(table: pd.DataFrame) -> None:
        """Checks that every column has a value in every row and at least two distinct ones."""
        for name in table.columns:
            values = table[name]
            if values.isna().any():
                raise ValueError(f'the column {name} has a missing value')
            if values.nunique() < 2:
                raise ValueError(
                    f'the column {name} takes one value only, '
                    "so no fit tells its effect from the intercept's: drop it"
                )

    @classmethod
    def _infer_metadata(cls, table: pd.DataFrame, factors: list[str]) -> dict[str, Column]:
        """The metadata inferred from the factors' codes and dtypes."""
        codes: dict[str, np.ndarray] = {}
        levels: dict[str, int] = {}
        for name in factors:
            codes[name], levels[name] = cls._code_levels(table[name])
        metadata: dict[str, Column] = {}
        for name in factors:
            nests_in = cls._find_superior(name, codes, levels)
            metadata[name] = Column(
                type='categorical', levels=levels[name], role='grouping_factor', nests_in=nests_in
            )
        for name in table.columns:
            if name not in factors:
                metadata[name] = cls._infer_covariate(table[name])
        return metadata

    @staticmethod
    def _code_levels(values: pd.Series) -> tuple[np.ndarray, int]:
        """A column's codes and its levels k."""
        # the levels in a categorical's order or sorted, each present in some row
        codes, levels = pd.factorize(values, sort=True)  # (n,) and (k,)
        return codes, len(levels)

    @classmethod
    def _find_superior(
        cls, factor: str, codes: dict[str, np.ndarray], levels: dict[str, int]
    ) -> str | None:
        """Infer the grouping factor's immediate superior based on relative group counts."""
        superior = None
        for other, other_codes in codes.items():
            fewer = levels[other] < levels[factor]
            if not fewer or not cls._nests(codes[factor], other_codes):
                continue
            # strictly more, so of two with as many groups the one named first stays
            if superior is None or levels[other] > levels[superior]:
                superior = other
        return superior

    @staticmethod
    def _nests(subordinate: np.ndarray, superior: np.ndarray) -> bool:
        """Check if each group of the subordinate factor lies within one group of the superior."""
        pairs = np.unique(np.stack([subordinate, superior], axis=1), axis=0)  # (u, 2)
        return len(pairs) == np.unique(subordinate).size

    @staticmethod
    def _infer_covariate(values: pd.Series) -> Column:
        dtype = values.dtype
        categorical = isinstance(dtype, pd.CategoricalDtype)
        k = values.nunique()
        # two values make a column binary whatever its dtype, as mixedbench reads one
        if k == 2:
            return Column(type='binary', levels=2)
        if categorical and dtype.ordered:
            return Column(type='ordered', levels=k)
        if categorical or pd.api.types.is_string_dtype(values):
            return Column(type='categorical', levels=k)
        # an integer dtype states no count (a year, a code, a row number), so a count is declared
        if pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype):
            return Column(type='continuous')
        raise ValueError(
            f'the column {values.name} has the dtype {dtype}, which states no column type: '
            'cast it to float, int, bool, str or category'
        )

    @classmethod
    def _read_grouping(cls, table: pd.DataFrame, metadata: dict[str, Column]) -> Grouping:
        """The grouping (the factors' codes, checked against levels, nesting and each other)."""
        factors: dict[str, Column] = {}
        codes: dict[str, np.ndarray] = {}
        for name, column in metadata.items():
            if column.role == 'grouping_factor':
                factors[name] = column
                codes[name] = cls._read_codes(table[name], column)
        cls._check_nesting(factors, codes)
        return Grouping(metadata=factors, codes=codes)

    @classmethod
    def _read_codes(cls, values: pd.Series, column: Column) -> np.ndarray:
        """A column's codes (checked against its k levels)."""
        codes, k = cls._code_levels(values)
        if k != column.levels:
            raise ValueError(
                f'the column {values.name} has {k} distinct values, '
                f'its metadata {column.levels} levels'
            )
        return codes

    @classmethod
    def _check_nesting(cls, factors: dict[str, Column], codes: dict[str, np.ndarray]) -> None:
        """Checks that each factor nests as declared and no two group the rows alike."""
        for name, column in factors.items():
            superior = column.nests_in
            if superior is not None:
                if superior not in factors:
                    raise ValueError(
                        f'the factor {name} nests in {superior}, which is no grouping factor'
                    )
                if not cls._nests(codes[name], codes[superior]):
                    raise ValueError(
                        f'the factor {name} has a group across two groups of {superior}'
                    )
        for name, other in combinations(factors, 2):
            within = cls._nests(codes[name], codes[other])
            around = cls._nests(codes[other], codes[name])
            if within and around:
                raise ValueError(
                    f'the factors {name} and {other} group the rows alike, one factor named twice'
                )

    @classmethod
    def _read_values(cls, values: pd.Series, column: Column) -> np.ndarray:
        """A covariate's values in its type's dtype (checked against its type):
        one of its k levels if coded, a number if continuous, a non-negative integer if a count.
        """
        if column.levels is not None:
            return cls._read_codes(values, column)
        if not pd.api.types.is_numeric_dtype(values.dtype):
            raise ValueError(
                f'the {column.type} column {values.name} holds {values.dtype}, not numbers'
            )
        if column.type == 'continuous':
            stored = values.to_numpy(dtype=column.dtype)  # (n,)
            # numbers that differ only beyond float32's digits (an epoch time) are stored alike
            if np.unique(stored).size < 2:
                raise ValueError(
                    f'the column {values.name} takes one value only as float32: rescale or drop it'
                )
            return stored
        counts = values.to_numpy(dtype=column.dtype)  # (n,)
        if (counts < 0).any() or (counts != values.to_numpy()).any():
            raise ValueError(
                f'the count column {values.name} holds a negative value or a fraction: '
                'read it as continuous, '
                'or drop the rows where a negative value marks a missing one'
            )
        return counts
