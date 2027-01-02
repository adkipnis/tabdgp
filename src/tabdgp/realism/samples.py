"""samples.py defines how we compare two samples of tables that are not paired.

The four measures of `paired.py` need draws that are paired with a real table. Some comparisons have
no such pairs (e.g. two sets of real tables, or the column types that our simulator draws by
default). There, we measure how well a classifier tells the two samples apart on all axes at once
(the classifier two-sample test, C2ST) and how far they lie apart on each axis.

An axis is one of the statistics that summarize a table (see `summary.py`), and NaN if it is
undefined on a specific table.

contents:
---------
c2st        tests whether a classifier tells two samples apart
distances   measures how far two samples lie apart on each axis
"""

from __future__ import annotations

import numpy as np
from bayesvet.nulls import Comparison
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from tabdgp.realism.utils import rank_among

FOLDS = 5  # of the c2st


# =====================================================================================
# the classifier two-sample test
# =====================================================================================


def c2st(
    a: np.ndarray,  # (s, p)
    b: np.ndarray,  # (s', p)
    sources_a: np.ndarray,  # (s,)
    sources_b: np.ndarray,  # (s',)
    rng: np.random.Generator,
    permutations: int = 200,
) -> Comparison:
    """Returns the AUC of a random forest that tells the tables of one sample from those of the
    other, averaged over five stratified folds, with its permutation null. The AUC is about 0.5 for
    a forest that cannot tell them apart, and 1 for one that always can.

    Based on BayesVet's c2st, but no source is ever split, as the forest could otherwise recognize a
    table by its source. Thus, we test the forest on sources that it was not trained on, and the
    null permutes whole sources. A name in both `sources_a` and `sources_b` is one source.
    """
    features, labels = _rank_pooled(a, b)  # (s + s', p), (s + s',)
    names = np.concatenate([sources_a, sources_b])  # (s + s',)
    _, source_of = np.unique(names, return_inverse=True)  # (s + s',)
    fewest = _count_fewest_sources(labels, source_of)
    if fewest < FOLDS:
        raise ValueError(f'a sample has {fewest} sources, fewer than the {FOLDS} folds')

    auc = _measure_auc(features, labels, source_of, rng)
    null = np.empty(permutations)
    for permutation in range(permutations):
        permuted = _permute_sources(labels, source_of, rng)  # (s + s',)
        null[permutation] = _measure_auc(features, permuted, source_of, rng)
    return Comparison(statistic=auc, null=null)


def _count_fewest_sources(
    labels: np.ndarray,  # (s + s',)
    source_of: np.ndarray,  # (s + s',)
) -> int:
    """Counts the sources of each sample and returns the smaller count."""
    sources_a = np.unique(source_of[labels == 0])
    sources_b = np.unique(source_of[labels == 1])
    return min(len(sources_a), len(sources_b))


def _measure_auc(
    features: np.ndarray,  # (s + s', p)
    labels: np.ndarray,  # (s + s',)
    source_of: np.ndarray,  # (s + s',)
    rng: np.random.Generator,
) -> float:
    """Returns the AUC, averaged over five stratified folds that keep each source whole."""
    seed = int(rng.integers(2**32))
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    aucs = np.empty(FOLDS)
    for fold, (train, test) in enumerate(folds.split(features, labels, source_of)):
        model = RandomForestClassifier(min_samples_leaf=5, random_state=seed)
        model.fit(features[train], labels[train])
        probabilities = model.predict_proba(features[test])[:, 1]  # (test,)
        aucs[fold] = roc_auc_score(labels[test], probabilities)
    return float(aucs.mean())


def _permute_sources(
    labels: np.ndarray,  # (s + s',)
    source_of: np.ndarray,  # (s + s',)
    rng: np.random.Generator,
) -> np.ndarray:
    """Returns the labels after each source changed its sample with probability 1/2. We repeat this
    until both samples have enough sources, as a fold without one of the samples has no AUC.
    """
    fewest = 0
    while fewest < FOLDS:
        changes = rng.random(source_of.max() + 1) < 0.5  # (sources,)
        permuted = np.where(changes[source_of], 1 - labels, labels)  # (s + s',)
        fewest = _count_fewest_sources(permuted, source_of)
    return permuted  # (s + s',)


# =====================================================================================
# the distance per axis
# =====================================================================================


def distances(
    a: np.ndarray,  # (s, p)
    b: np.ndarray,  # (s', p)
) -> np.ndarray:
    """Returns how far two samples lie apart on each axis (the Wasserstein-1 distance of their
    pooled ranks). It is 0 if they are distributed alike, and 0.5 if all values of one sample lie
    below all values of the other. It can exceed 0.5 if one sample shows the axis more often, as we
    rank a missing value at -1.
    """
    ranks, labels = _rank_pooled(a, b)  # (s + s', p), (s + s',)
    ranks_a = ranks[labels == 0]  # (s, p)
    ranks_b = ranks[labels == 1]  # (s', p)
    measured = np.empty(ranks.shape[1])  # (p,)
    for axis in range(ranks.shape[1]):
        measured[axis] = wasserstein_distance(ranks_a[:, axis], ranks_b[:, axis])
    return measured  # (p,)


# =====================================================================================
# the pooled ranks
# =====================================================================================


def _rank_pooled(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ranks the tables of both samples together, per axis. A missing value gets the rank -1, so
    that it lies below all others. Also returns the sample of each table (0 for `a`, 1 for `b`).
    """
    pooled = np.concatenate([a, b])  # (s, p)
    labels = np.repeat([0, 1], [len(a), len(b)])  # (s,)
    ranks = rank_among(pooled, pooled)  # (s, p)
    ranks[np.isnan(ranks)] = -1.0
    return ranks, labels
