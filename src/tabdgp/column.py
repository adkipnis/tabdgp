"""column.py defines the metadata of a column, and the grouping factors as columns of group codes.

contents:
---------
Column     holds the metadata of one column, and checks it
Grouping   holds the grouping factors, and broadcasts values from one unit to another
"""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

MARGINAL_FIELDS = {
    'normal': [],
    'lognormal': ['lognormal_sigma'],
    'student_t': ['student_df'],
    'beta': ['beta_a', 'beta_b'],
    'uniform': [],
    'zero_inflated_lognormal': ['lognormal_sigma', 'zero_share'],
    'normal_mixture': ['mixture_gap', 'mixture_weight'],
    'poisson': ['poisson_log_rate'],
}  # based on scamd's marginals
Marginal = Literal[tuple(MARGINAL_FIELDS)]  # for pydantic  # pyrefly: ignore[invalid-literal]
MarginalType = Literal['continuous', 'count']  # the types with a marginal family
PlainType = Literal[MarginalType, 'binary']  # the types stated without a k
LeveledType = Literal['categorical', 'ordered']  # the types stated with their k
ColumnType = Literal[PlainType, LeveledType]
Role = Literal['covariate', 'grouping_factor', 'outcome']

# =====================================================================================
# column metadata
# =====================================================================================


@pydantic_dataclass(frozen=True)
class Column:
    """Metadata of one observed column."""

    type: ColumnType
    levels: int | None = None  # k
    role: Role = 'covariate'
    nests_in: str | None = None  # the superior grouping factor of a nested one
    marginal: Marginal | None = None  # a continuous or count column's family, if a plan drew it
    parameters: dict[str, float] = Field(default_factory=dict)  # its drawn values, by field name

    def __post_init__(self) -> None:
        # a grouping factor's codes label its groups, unordered at any m
        if self.role == 'grouping_factor' and self.type != 'categorical':
            raise ValueError(f'a grouping factor cannot be {self.type}')
        if self.role != 'grouping_factor' and self.nests_in is not None:
            raise ValueError(f'a {self.role} cannot nest in {self.nests_in}')

        # a covariate or the outcome is binary at exactly k = 2, categorical or ordered from k = 3
        if self.type in get_args(MarginalType):
            agree = self.levels is None
        elif self.type == 'binary':
            agree = self.levels == 2
        else:  # categorical | ordered
            fewest = 2 if self.role == 'grouping_factor' else 3
            agree = self.levels is not None and self.levels >= fewest
        if not agree:
            raise ValueError(f'a {self.type} column cannot have {self.levels} levels')

        # a count is poisson, a continuous column a family of marginal_shares, a coded one none
        # (a column no plan drew has none either, e.g. a model's y or a real table's column)
        if self.type == 'count':
            agree = self.marginal in [None, 'poisson']
        elif self.type == 'continuous':
            agree = self.marginal != 'poisson'
        else:
            agree = self.marginal is None
        if not agree:
            raise ValueError(f'a {self.type} column cannot have the marginal {self.marginal}')

        # parameters hold exactly the values this column drew from the hyperprior, by field name
        # (a factor's size_alpha, a marginal's fields or a coded column's level_alpha)
        if self.role == 'grouping_factor':
            # an unbalanced factor draws the concentration of its sizes, a balanced one nothing
            own = ['size_alpha'] if 'size_alpha' in self.parameters else []
        elif self.marginal is not None:
            own = MARGINAL_FIELDS[self.marginal]
        elif self.levels is not None and 'level_alpha' in self.parameters:
            own = ['level_alpha']  # a planned coded column's concentration
        else:
            own = []  # a column no plan drew (e.g. the outcome or a real table's column)
        if self.parameters.keys() != set(own):
            raise ValueError(f'a {self.type} column draws {own}, not {list(self.parameters)}')

    @property
    def dtype(self) -> type[np.generic]:
        # a continuous column shares the covariates' float32, a count or codes are integers
        return np.float32 if self.type == 'continuous' else np.int64

    @property
    def design_columns(self) -> int:
        if self.role != 'covariate':
            return 0  # a factor's codes index random effects, the outcome is what is predicted
        return 1 if self.levels is None else self.levels - 1


# =====================================================================================
# the grouping
# =====================================================================================


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Grouping:
    """A dataset's grouping factors (g0, g1, ...) and the arithmetic of their units.
    A unit (of observation) is the row or one factor;
    a node at a factor's unit has one value per group.
    """

    metadata: dict[str, Column]
    codes: dict[str, np.ndarray]  # (n,) int64 each, every row's group

    def trace_chain(self, unit: str) -> list[str]:
        """The units a node at this unit may read, superior first."""
        if unit == 'row':
            return [*self.metadata, 'row']
        chain = [unit]
        superior = self.metadata[unit].nests_in
        while superior is not None:
            chain = [superior, *chain]
            superior = self.metadata[superior].nests_in
        return chain

    def broadcast(self, values: np.ndarray, from_unit: str, to_unit: str) -> np.ndarray:
        """Copies each group's value at from_unit to every row or subordinate group within it."""
        if from_unit not in self.trace_chain(to_unit):
            raise ValueError(f'{from_unit} is not in the chain of {to_unit}')
        if from_unit == to_unit:
            return values
        superior = self.codes[from_unit]  # (n,)
        if to_unit == 'row':
            return values[superior]
        # every row of a subordinate group carries its superior group's code, so any row's will do
        superior_of = np.empty(self.metadata[to_unit].levels, dtype=np.int64)  # (m,)
        superior_of[self.codes[to_unit]] = superior
        return values[superior_of]
