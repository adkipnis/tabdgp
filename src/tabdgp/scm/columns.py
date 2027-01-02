"""columns.py defines the grouping factors, the column plan, and column values that an SCM draws.

A column's values are sampled from its marginal distribution; only the dependency
structure between columns carries over from the SCM by rank-matching (like in Copulas).

contents:
---------
assign       draws the grouping factors, with each row assigned to one group per factor
plan         returns x0, x1, ... as stated or drawn until the budget is met, then y
rank_match   samples the values of a column, and puts them in the order of its node
"""

from __future__ import annotations

import math
from typing import get_args

import numpy as np

from tabdgp.column import MARGINAL_FIELDS, Column, Grouping, MarginalType, PlainType, Role
from tabdgp.field import Shares
from tabdgp.scm.hyperprior import Scm, StatedColumn

# =====================================================================================
# the grouping factors
# =====================================================================================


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
