"""How closely simulated tables resemble real ones."""

from tabdgp.realism.paired import (
    FEWEST_DRAWS,
    FEWEST_TABLES,
    NEIGHBORS,
    RESAMPLINGS,
    TOLERANCE,
    Judgment,
    Judgments,
    Measure,
    judge,
    judge_ranks,
    measure_bias,
    measure_dispersion,
    measure_diversity,
    measure_fidelity,
    rank_tables,
)
from tabdgp.realism.samples import c2st, distances

__all__ = [
    'FEWEST_DRAWS',
    'FEWEST_TABLES',
    'NEIGHBORS',
    'RESAMPLINGS',
    'TOLERANCE',
    'Judgment',
    'Judgments',
    'Measure',
    'c2st',
    'distances',
    'judge',
    'judge_ranks',
    'measure_bias',
    'measure_dispersion',
    'measure_diversity',
    'measure_fidelity',
    'rank_tables',
]
