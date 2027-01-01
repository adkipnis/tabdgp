"""column.py defines the grouping factors, the column plan, and column values.

A column's values are sampled from its marginal distribution; only the dependency
structure between columns carries over from the SCM by rank-matching (like in Copulas).

pipeline:
---------
1. _nest_factors      draws how many factors each grouping factor nests in
2. _sample_sizes      draws the sizes of the groups of a factor
3. assign             assigns each row to one group per factor
4. _draw_type         draws the type of a column and its k (unless a study states them)
5. _resolve_column    draws the marginal family of a column, or how unequal its levels are
6. plan               returns x0, x1, ... as stated or drawn until the budget is met, then y
7. _sample_marginal   samples the values of a continuous column or a count
   _sample_codes      samples the codes of a column with levels
8. rank_match         puts these values in the order of the node (tied node values share one)
"""

from __future__ import annotations

import math
from typing import Literal, get_args

import numpy as np
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

from tabdgp.field import Shares
from tabdgp.scm import (
    MARGINAL_FIELDS,
    LeveledType,
    Marginal,
    MarginalType,
    PlainType,
    Scm,
    StatedColumn,
)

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
            agree = self.marginal in [None, *Scm.categories('marginal_shares')]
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


def assign(resolved: Scm, rng: np.random.Generator) -> Grouping:
    """The grouping factors (g0, g1, ...), each row assigned to one group per factor."""
    depths = _nest_factors(resolved, rng)
    # what the next factor's groups split, each row's element among them, and its bound:
    # the rows, each row its own element, unless a subordinate factor nests in it
    unnested = resolved.rows, np.arange(resolved.rows), resolved.rows
    elements, element_of, high = unnested
    metadata: dict[str, Column] = {}
    codes: dict[str, np.ndarray] = {}
    # bottom up, so that a superior factor splits the groups of the subordinate one nested in it
    for i in reversed(range(len(depths))):
        name = f'g{i}'
        groups = resolved.resolve_groups(i, depths[i], rng, high)
        sizes, parameters = _sample_sizes(elements, groups, resolved, rng)
        sorted_groups = np.repeat(np.arange(groups), sizes)  # (elements,)
        group_of = rng.permutation(sorted_groups)  # (elements,)
        codes[name] = group_of[element_of]  # (n,)
        metadata[name] = Column(
            type='categorical',
            levels=groups,
            role='grouping_factor',
            nests_in=f'g{i - 1}' if depths[i] else None,
            parameters=parameters,
        )
        if depths[i]:
            # the previous factor splits this one's groups into fewer
            elements, element_of, high = groups, codes[name], groups - 1
        else:
            elements, element_of, high = unnested
    # in index order: superior before subordinate along a chain
    return Grouping(metadata=dict(reversed(metadata.items())), codes=dict(reversed(codes.items())))


def _nest_factors(resolved: Scm, rng: np.random.Generator) -> list[int]:
    """Each factor's depth (the number of factors superior to it)."""
    depths: list[int] = []
    for i in range(resolved.factors):
        nested = i > 0 and rng.random() < resolved.nested_share
        depths.append(depths[-1] + 1 if nested else 0)
    return depths


def _sample_sizes(
    elements: int, groups: int, resolved: Scm, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, float]]:
    """The group sizes over the elements (equal or Dirichlet-multinomial) and the fields drawn."""
    if rng.random() < resolved.balanced_share:
        # e // m each, the remainder one more for the first groups
        sizes = elements // groups + (np.arange(groups) < elements % groups)  # (m,)
        return sizes, {}
    # one element per group, the rest multinomial over Dirichlet(size_alpha) shares
    size_alpha = resolved.resolve_field('size_alpha', rng)
    shares = rng.dirichlet(np.full(groups, size_alpha))  # (m,)
    rest = rng.multinomial(elements - groups, shares)  # (m,)
    sizes = 1 + rest  # (m,)
    return sizes, {'size_alpha': size_alpha}


# =====================================================================================
# the column plan
# =====================================================================================


def plan(resolved: Scm, rng: np.random.Generator) -> dict[str, Column]:
    """Returns the columns x0, x1, ... as a study states them, or draws them one by one until their
    design columns fill the budget. The outcome y comes last (if its model is the SCM).
    """
    columns: dict[str, Column] = {}
    if resolved.columns is None:
        remainder = resolved.design_columns
        while remainder > 0:
            # k − 1 may not overflow the budget
            drawn = _draw_type(resolved.type_shares, remainder + 1, resolved, rng)
            column = _resolve_column(drawn, 'covariate', resolved, rng)
            columns[f'x{len(columns)}'] = column
            remainder -= column.design_columns
    else:
        for stated in resolved.columns:
            columns[f'x{len(columns)}'] = _resolve_column(stated, 'covariate', resolved, rng)
    if resolved.outcome_source == 'scm':
        outcome = resolved.outcome_column
        if outcome is None:
            shares = resolved.outcome_type_shares
            outcome = _draw_type(shares, resolved.outcome_max_levels, resolved, rng)
        columns['y'] = _resolve_column(outcome, 'outcome', resolved, rng)
    return columns


def _draw_type(shares: Shares, limit: int, resolved: Scm, rng: np.random.Generator) -> StatedColumn:
    """Draws the type of a column and its k (if the type needs one), in the form in which a study
    would state them (e.g. `('categorical', 4)`).

    `limit` is the largest k that this one column may take: what is left of the budget for a
    covariate, and `outcome_max_levels` for y. A study can also set `max_levels`, which limits every
    column.
    """
    type = shares.choose(rng)
    if type in get_args(PlainType):
        return type
    extra = rng.geometric(resolved.levels_p)  # 1, 2, ...
    levels = min(2 + int(extra), limit)
    if resolved.max_levels is not None:
        levels = min(levels, resolved.max_levels)
    # a column with 2 levels is binary, whatever its drawn type
    return 'binary' if levels == 2 else (type, levels)


def _resolve_column(
    stated: StatedColumn, role: Role, resolved: Scm, rng: np.random.Generator
) -> Column:
    """Draws the marginal family of a column and its parameters, or how unequal its levels are."""
    if stated in get_args(MarginalType):
        if stated == 'continuous':
            family = resolved.marginal_shares.choose(rng)
        else:
            family = 'poisson'  # a count's only family, so it is not among marginal_shares'
        parameters = {
            field: resolved.resolve_field(field, rng) for field in MARGINAL_FIELDS[family]
        }
        return Column(type=stated, role=role, marginal=family, parameters=parameters)
    if stated == 'binary':
        type, levels = 'binary', 2
    else:
        type, levels = stated
    parameters = {'level_alpha': resolved.resolve_field('level_alpha', rng)}
    return Column(type=type, role=role, levels=levels, parameters=parameters)


# =====================================================================================
# the values
# =====================================================================================


def rank_match(node: np.ndarray, column: Column, rng: np.random.Generator) -> np.ndarray:
    """Draws and sorts the column's values in its node's order:
    a marginal sample if continuous or a count, level codes otherwise.
    """
    distinct, rank = np.unique(node, return_inverse=True)  # (u,), (e,) each element's dense rank
    u = len(distinct)
    if column.marginal is None:
        by_rank = _sample_codes(u, column, rng)  # (u,)
    else:
        sample = _sample_marginal(u, column, rng)  # (u,)
        by_rank = np.sort(sample).astype(column.dtype)  # (u,)
    # the sorted values placed by the node's ranks are a permutation of them (Iman and Conover 1982)
    return by_rank[rank]


def _sample_marginal(size: int, column: Column, rng: np.random.Generator) -> np.ndarray:
    parameters = column.parameters
    match column.marginal:
        case 'normal':
            return rng.standard_normal(size)
        case 'lognormal':
            return rng.lognormal(0, parameters['lognormal_sigma'], size)
        case 'student_t':
            return rng.standard_t(parameters['student_df'], size)
        case 'beta':
            return rng.beta(parameters['beta_a'], parameters['beta_b'], size)
        case 'uniform':
            return rng.random(size)
        case 'zero_inflated_lognormal':
            zero = rng.random(size) < parameters['zero_share']  # (size,)
            # fix for constant columns
            if zero.all():
                zero[0] = False
            positive = rng.lognormal(0, parameters['lognormal_sigma'], size)  # (size,)
            return np.where(zero, 0, positive)
        case 'normal_mixture':
            minor = rng.random(size) < parameters['mixture_weight']  # (size,)
            normal = rng.standard_normal(size)  # (size,)
            return normal + parameters['mixture_gap'] * minor
        case 'poisson':
            rate = math.exp(parameters['poisson_log_rate'])
            counts = rng.poisson(rate, size)  # (size,)
            # fix for constant columns
            if (counts == counts[0]).all():
                counts[0] += 1
            return counts


def _sample_codes(size: int, column: Column, rng: np.random.Generator) -> np.ndarray:
    """The level codes of size values in rank order, in k blocks sized by drawn shares."""
    k = column.levels
    shares = rng.dirichlet(np.full(k, column.parameters['level_alpha']))  # (k,)
    # one value per level first, the rest split in proportion to the shares
    floor = 1 if size >= k else 0
    edges = np.round(np.cumsum(shares) * (size - floor * k)).astype(np.int64)  # (k,)
    counts = np.diff(edges, prepend=0) + floor  # (k,)
    codes_by_rank = np.repeat(np.arange(k), counts)  # (size,)
    if column.type == 'categorical':
        # nominal levels have no order along the node (permuting the labels is TabICL v1's idea)
        labels = rng.permutation(k)  # (k,)
        codes_by_rank = labels[codes_by_rank]
    return codes_by_rank
