"""dataset.py defines the pipeline and its output:
one dataset as a pure function of its key and its SCM hyperprior.

pipeline:
---------
1.  _seed_sequence        seeds one generator from the key (the later steps draw from it)
2.  Scm.resolve_dataset   draws the hyperparameters that the whole dataset shares
3.  assign                draws the grouping factors under these hyperparameters
4.  plan                  draws the metadata of each column (y last)
5.  connect               draws the graph over these factors and columns and the latent nodes
6.  propagate             computes the values of each node of this graph (those of y are the score)
7.  _rank_match_columns   gives each covariate its marginal, in the order of these values
8.  _broadcast_latent     copies the values of the latent nodes to the rows
9.  Covariates            holds the covariates, their metadata, the grouping and the score
10. rank_match            gives y its marginal, in the order of this score
11. draw_dataset          returns the dataset (the grouping factors first, y last)

On drawn or supplied covariates, model_outcome draws the outcome of a model instead, from the first
child stream of the key.
"""

from __future__ import annotations

from importlib.metadata import version

import numpy as np
import pandas as pd
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from tabdgp.column import Column, Grouping
from tabdgp.covariates import Covariates
from tabdgp.models.glm import Model, run_model
from tabdgp.outcome import Outcome
from tabdgp.scm.columns import assign, plan, rank_match
from tabdgp.scm.graph import Graph, connect
from tabdgp.scm.hyperprior import Scm
from tabdgp.scm.mechanism import propagate

VERSION = version('tabdgp')
NUMPY_VERSION = version('numpy')

# =====================================================================================
# the dataset
# =====================================================================================


@pydantic_dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Dataset:
    """A dataset draw in its white-box format.
    Each array is stored as drawn (not copied), so a consumer can share its memory.
    """

    covariates: Covariates  # the grouping factors and the covariates, the score under 'scm'
    graph: Graph
    latent: dict[str, np.ndarray]  # (n,) each, z-scored over its groups if group-level
    outcome: Outcome | None  # y under 'scm', None under 'none'
    hyperparameters: Scm  # after resolution
    seed: int  # the corpus
    index: int  # the dataset within its corpus
    version: str  # of TabDGP; a key reproduces a dataset only within one version
    numpy_version: str  # its generator's streams may change between numpy releases

    @property
    def columns(self) -> dict[str, np.ndarray]:
        """The covariates' columns, then the outcome's (y last)."""
        if self.outcome is None:
            return self.covariates.columns
        return {**self.covariates.columns, **self.outcome.columns}  # (n,) each

    @property
    def metadata(self) -> dict[str, Column]:
        if self.outcome is None:
            return self.covariates.metadata
        return {**self.covariates.metadata, **self.outcome.metadata}

    def to_pandas(self) -> pd.DataFrame:
        """The columns as a table (the latent nodes left out)."""
        table: dict[str, np.ndarray | pd.Categorical] = {}
        for name, column in self.metadata.items():
            values = self.columns[name]
            # a coded column is a categorical over its codes 0..k − 1, ordered if its type is
            if column.levels is not None:
                ordered = column.type == 'ordered'
                values = pd.Categorical.from_codes(values, range(column.levels), ordered=ordered)
            table[name] = values
        return pd.DataFrame(table)


# =====================================================================================
# the draw
# =====================================================================================


def draw_dataset(seed: int, index: int, scm: Scm) -> Dataset:
    """Dataset `index` of the corpus `seed`, the same bits whatever else is drawn."""
    rng = np.random.default_rng(_seed_sequence(seed, index))
    resolved = scm.resolve_dataset(rng)

    # the grouping before the graph, which draws each node's unit among the grouping factors
    grouping = assign(resolved, rng)
    planned = plan(resolved, rng)  # the covariate columns, then y's under the SCM
    # y's planned column is the outcome's, the rest the graph's and the covariates'
    covariate_metadata = {name: column for name, column in planned.items() if name != 'y'}
    graph = connect(resolved, grouping, covariate_metadata, rng)
    nodes = propagate(graph, resolved, grouping, rng)  # each at its unit
    covariate_columns = _rank_match_columns(nodes, covariate_metadata, graph, grouping, rng)
    latent = _broadcast_latent(nodes, graph, grouping)
    covariates = Covariates(
        columns={**grouping.codes, **covariate_columns},
        metadata={**grouping.metadata, **covariate_metadata},
        grouping=grouping,
        y_score=nodes.get('y'),  # (n,) as y's node is at the row, None under 'none'
    )

    # under the SCM, y rank-matched onto its marginal at the score the covariates carry
    outcome = None
    if resolved.outcome_source == 'scm':
        y = rank_match(covariates.y_score, planned['y'], rng)  # (n,)
        outcome = Outcome(columns={'y': y}, metadata={'y': planned['y']})
    return Dataset(
        covariates=covariates,
        graph=graph,
        latent=latent,
        outcome=outcome,
        hyperparameters=resolved,
        seed=seed,
        index=index,
        version=VERSION,
        numpy_version=NUMPY_VERSION,
    )


def _seed_sequence(seed: int, index: int) -> np.random.SeedSequence:
    """The key's seed sequence, the one source of every draw keyed by seed and index."""
    return np.random.SeedSequence([seed, index])


def _rank_match_columns(
    nodes: dict[str, np.ndarray],
    metadata: dict[str, Column],
    graph: Graph,
    grouping: Grouping,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    unit = dict(zip(graph.names, graph.unit))
    columns: dict[str, np.ndarray] = {}
    for name, column in metadata.items():
        values = rank_match(nodes[name], column, rng)  # (e,) one per group of its unit, or per row
        columns[name] = grouping.broadcast(values, unit[name], 'row')  # (n,)
    return columns


def _broadcast_latent(
    nodes: dict[str, np.ndarray], graph: Graph, grouping: Grouping
) -> dict[str, np.ndarray]:
    latent: dict[str, np.ndarray] = {}
    for name, unit, is_latent in zip(graph.names, graph.unit, graph.latent):
        if is_latent:
            latent[name] = grouping.broadcast(nodes[name], unit, 'row')  # (n,)
    return latent


def model_outcome(seed: int, index: int, covariates: Covariates, model: Model) -> Outcome:
    """A model's outcome on drawn or given covariates, keyed like a dataset."""
    # the key's first child stream, since the draw reads the root's numbers
    [child] = _seed_sequence(seed, index).spawn(1)
    return run_model(model, covariates, np.random.default_rng(child))
