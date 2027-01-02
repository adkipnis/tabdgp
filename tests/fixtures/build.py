"""Hand-built inputs the module tests share: point-mass shares, stated columns of every type,
continuous columns by name,
a grouping from code lists, covariates from both or from hand-written columns, a model's y column,
an outcome from y's values, a model that draws nothing and a graph from parent lists.
Also the between-group share the grouped tests measure.
"""

from __future__ import annotations

import numpy as np

from tabdgp.column import Column, Grouping
from tabdgp.covariates import Covariates
from tabdgp.field import Hyperprior
from tabdgp.outcome import Outcome
from tabdgp.scm.graph import Graph
from tabdgp.scm.hyperprior import Scm

# a model writes its columns without a marginal or parameters
Y = Column(type='continuous', role='outcome')

# every column type stated once, 1 + 3 + 1 + 1 + 2 = 8 design columns
STATED = ('continuous', ('categorical', 4), 'binary', 'count', ('ordered', 3))


def point(field: str, category: str, hyperprior: type[Hyperprior] = Scm) -> dict[str, float]:
    """Shares of a hyperprior's field that put all mass on one category."""
    shares: dict[str, float] = {}
    for name in hyperprior.categories(field):
        shares[name] = 1.0 if name == category else 0.0
    return shares


def columns_of(names: list[str]) -> dict[str, Column]:
    """Continuous columns of these names, a plan whose columns any unit can hold."""
    columns: dict[str, Column] = {}
    for name in names:
        columns[name] = Column(type='continuous', marginal='normal')
    return columns


def grouping_of(codes: list[list[int]], nests_in: list[str | None] | None = None) -> Grouping:
    """A grouping of the grouping factors g0, g1, ..., codes[i] listing each row's group of g{i}."""
    # without nests_in, every grouping factor is crossed
    if nests_in is None:
        nests_in = [None] * len(codes)
    metadata: dict[str, Column] = {}
    arrays: dict[str, np.ndarray] = {}
    for i, (codes_of_i, nests_in_of_i) in enumerate(zip(codes, nests_in)):
        metadata[f'g{i}'] = Column(
            type='categorical',
            levels=max(codes_of_i) + 1,
            role='grouping_factor',
            nests_in=nests_in_of_i,
        )
        arrays[f'g{i}'] = np.array(codes_of_i, dtype=np.int64)  # (n,)
    return Grouping(metadata=metadata, codes=arrays)


def covariates_of(codes: list[list[int]], names: list[str], rows: int | None = None) -> Covariates:
    """Covariates of a grouping from code lists and continuous columns of these names
    (each column and the score count the rows up from 0).
    """
    grouping = grouping_of(codes)
    # a flat table has no codes to count its rows, so it passes rows
    if rows is None:
        rows = len(codes[0])
    columns = dict(grouping.codes)
    for name in names:
        columns[name] = np.arange(rows, dtype=np.float32)  # (n,)
    return Covariates(
        columns=columns,
        metadata={**grouping.metadata, **columns_of(names)},
        grouping=grouping,
        y_score=np.arange(rows, dtype=np.float32),
    )


def flat_covariates_of(columns: dict[str, tuple[Column, list]]) -> Covariates:
    """Flat covariates of hand-written columns, each in its type's dtype."""
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Column] = {}
    for name, (column, values) in columns.items():
        arrays[name] = np.array(values, dtype=column.dtype)  # (n,)
        metadata[name] = column
    return Covariates(columns=arrays, metadata=metadata, grouping=grouping_of([]), y_score=None)


def outcome_of(column: Column, values: list) -> Outcome:
    """A model's y of the column's type."""
    y = Column(type=column.type, levels=column.levels, role='outcome')
    return Outcome(columns={'y': np.array(values, dtype=y.dtype)}, metadata={'y': y})


def draw_nothing(covariates: object, rng: np.random.Generator) -> None:
    """A model's signature, for a model the test never calls."""


def graph_of(
    parents: list[list[int]],
    mechanism: list[str | None] | None = None,
    activation: str = 'tanh',
    noise_scale: float = 0.1,
    init_scale: float = 1.0,
    unit: list[str] | None = None,
    group_share: float = 0.5,
    group_factor: str | None = None,
) -> Graph:
    """A graph of nodes x0, x1, ..., parents[j] listing node j's parents."""
    v = len(parents)
    adjacency = np.zeros((v, v), dtype=bool)  # (v, v)
    for j, parents_of_j in enumerate(parents):
        adjacency[j, parents_of_j] = True

    # without a mechanism, a root has none and every other node is linear
    if mechanism is None:
        mechanism = [None if not parents_of_j else 'linear' for parents_of_j in parents]
    # without units, every node is at the row and the graph is flat
    if unit is None:
        unit = ['row'] * v

    # a node with parents takes the noise scale, an MLP node also the activation and the init scale
    mlp = np.array([family == 'mlp' for family in mechanism], dtype=bool)  # (v,)
    root = ~adjacency.any(axis=1)  # (v,)

    # a node j whose unit is g{j} is that grouping factor,
    # and if there is one, every row-unit node takes the group share
    # and the group factor (the first unless given)
    names = [f'g{j}' if unit[j] == f'g{j}' else f'x{j}' for j in range(v)]
    factors = [name for name in names if name.startswith('g')]
    mixed = [unit_j == 'row' and bool(factors) for unit_j in unit]  # (v,)
    if group_factor is None and factors:
        group_factor = factors[0]

    return Graph(
        names=names,
        parents=adjacency,
        latent=np.zeros(v, dtype=bool),
        mechanism=mechanism,
        activation=[activation if is_mlp else None for is_mlp in mlp],
        noise_scale=[None if is_root else noise_scale for is_root in root],
        init_scale=[init_scale if is_mlp else None for is_mlp in mlp],
        unit=unit,
        group_share=[group_share if is_mixed else None for is_mixed in mixed],
        group_factor=[group_factor if is_mixed else None for is_mixed in mixed],
    )


def between_share(values: np.ndarray, codes: np.ndarray) -> float:
    """The share of a column's variance that lies between the groups of a grouping factor."""
    values = values.astype(np.float64)
    means = np.bincount(codes, weights=values) / np.bincount(codes)  # (m,)
    between = ((means[codes] - values.mean()) ** 2).sum()
    total = ((values - values.mean()) ** 2).sum()
    return float(between / total)
