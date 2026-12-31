"""The realism checks of `Scm.flat()` (docs/realism.md), on the real flat tables that
experiments/realism/flat.py measured.
They redraw from the current code at the committed keys, so a changed default can break them.
Only the largest tables' draws are read from flat.py's file, which it has to write anew then.
The seeds, the draws and the schema check's gates are flat.py's and the content check's gates are
the realism module's, so the report and these tests judge alike.
The named gaps are this file's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabdgp import realism

# flat.py is a script's module, not a package's
sys.path.insert(0, str(Path(__file__).parents[1] / 'experiments' / 'realism'))

import flat

# =====================================================================================
# the named gaps
# =====================================================================================
# what the defaults fail today, each with its cause; the list may only shrink
# a cause marked as found after the run was not predicted, so it is weaker evidence than the others

NARROW_SIZES = 'the sizes are a coverage-first guess, narrower than the real tables'
TYPE_MIX = 'the type shares are a guess, and real tables hold more continuous columns'
NO_COUNT_COVARIATES = 'the defaults draw no count covariate (found after the run)'
FEW_CATEGORICAL = 'fewer real tables than drawn ones have a categorical or ordered column'
DISCRETE_NUMBERS = (
    'ties and heaping: real tables store rounded numbers, codes and years, '
    'and the defaults draw nearly every value distinct'
)
OVERDISPERSED_COUNTS = (
    "a real count y's variance exceeds its mean, and the defaults draw a Poisson count"
)
OVERDISPERSED_COUNT_COVARIATES = (
    'a real count covariate varies more than its mean, and at a stated type the defaults draw '
    'a Poisson count (found after the run)'
)
PARTLY_OVERDISPERSED = (
    'over-dispersion in part, since counts redrawn with the real mean and variance still fail; '
    'the rest is unknown (found after the run)'
)
UNKNOWN_ZEROS = (
    'unknown: counts redrawn with the real mean and variance still fail (found after the run)'
)
BALANCED_LEVELS = "a real categorical column's levels are more balanced than a drawn one's"
EXACT_DEPENDENCE = 'real tables hold rank-deficient designs, which the defaults almost never draw'
WEAK_CODED_RELATIONS = (
    'real binary and categorical columns relate more weakly to the other columns than drawn ones'
)
EXTREME_LEVERAGE = (
    'discrete numbers put real tables below their draws, and very strong relations between '
    'covariates put others above (the latter found after the run)'
)
MOSTLY_EXACT_DEPENDENCE = (
    'mostly exact dependence: real tables with a rank-deficient design lie above their draws '
    '(found after the run)'
)
UNIFORM_DEPENDENCE = (
    'the dependence varies too little between the draws at one schema, and exact dependence adds '
    'to it (found after the run)'
)
SMALL_ERRORS = (
    'small errors on most axes add up, also on axes that fail neither the bias nor the '
    'dispersion (found after the run)'
)
BIASED_AXES = 'the axes that fail the bias, discrete numbers first (found after the run)'

NAMED_GAPS = {
    'schema': {
        'rows < 20': NARROW_SIZES,
        'design_columns > 19': NARROW_SIZES,
        'design_columns > rows / 2': NARROW_SIZES,
        'continuous_share': TYPE_MIX,
        'count_share': NO_COUNT_COVARIATES,
        'binary_share': TYPE_MIX,
        'categorical_share': TYPE_MIX,
        'levels_median': FEW_CATEGORICAL,
        'levels_max': FEW_CATEGORICAL,
    },
    'content': {
        'continuous_distinct_share_median': DISCRETE_NUMBERS,
        'continuous_distinct_share_min': DISCRETE_NUMBERS,
        'continuous_mode_share_median': DISCRETE_NUMBERS,
        'continuous_mode_share_max': DISCRETE_NUMBERS,
        'y_continuous_distinct_share': DISCRETE_NUMBERS,
        'y_continuous_mode_share': DISCRETE_NUMBERS,
        'y_count_dispersion': OVERDISPERSED_COUNTS,
        'y_count_excess_kurtosis': OVERDISPERSED_COUNTS,
        'count_skewness_max': OVERDISPERSED_COUNT_COVARIATES,
        'count_excess_kurtosis_max': OVERDISPERSED_COUNT_COVARIATES,
        'count_dispersion_max': OVERDISPERSED_COUNT_COVARIATES,
        'count_distinct_share_median': PARTLY_OVERDISPERSED,
        'count_mode_share_median': PARTLY_OVERDISPERSED,
        'count_zero_excess_median': UNKNOWN_ZEROS,
        'categorical_largest_level_share_median': BALANCED_LEVELS,
        'categorical_smallest_level_share_min': BALANCED_LEVELS,
        'level_balance_median': BALANCED_LEVELS,
        'condition_index': EXACT_DEPENDENCE,
        'binary_relation_max': WEAK_CODED_RELATIONS,
        'categorical_relation_max': WEAK_CODED_RELATIONS,
        'corrected_relation_median': UNIFORM_DEPENDENCE,
        'corrected_relation_p90': MOSTLY_EXACT_DEPENDENCE,
        'leverage': EXTREME_LEVERAGE,
    },
    'joint': {
        'diversity': SMALL_ERRORS,
        'fidelity': BIASED_AXES,
    },
}

# =====================================================================================
# the real tables and their draws
# =====================================================================================

# a larger table takes too long to redraw in a test
MOST_REDRAWN_CELLS = 10**6


@pytest.fixture(scope='module')
def judged() -> realism.Judgments:
    """The defaults judged on every held-out table that is not too large to draw."""
    tables = flat.select_tables(pd.read_csv(flat.REAL), 'default')
    schemas = flat.measure_real_schemas(tables)
    redrawn = (schemas['rows'] * schemas['design_columns'] <= MOST_REDRAWN_CELLS).to_numpy()
    draws = np.empty((len(tables), flat.DRAWS, len(flat.AXES)))  # (t, s, p)
    draws[redrawn] = flat.draw_tables('default', tables[redrawn])
    draws[~redrawn] = flat.read_draws('default', tables[~redrawn])
    return flat.judge_draws('default', tables, draws)


# =====================================================================================
# the schema check
# =====================================================================================


def test_a_schema_enters_by_its_sizes_its_type_shares_and_its_levels() -> None:
    """A leveled column of k levels takes k − 1 design columns.
    The levels are read over the categorical and ordered columns, since binary's k = 2 is its type.
    """
    columns = ['continuous', 'continuous', 'count', 'binary', ['categorical', 3], ['ordered', 6]]
    assert flat.measure_schema({'rows': 40, 'columns': [*columns, 'binary', 'binary']}) == {
        'rows': 40,
        'design_columns': 13,
        'continuous_share': 0.25,
        'count_share': 0.125,
        'binary_share': 0.375,
        'categorical_share': 0.125,
        'ordered_share': 0.125,
        'levels_median': 4.5,
        'levels_max': 6,
    }


def test_a_schema_without_a_categorical_or_ordered_column_shows_no_levels() -> None:
    measured = flat.measure_schema({'rows': 40, 'columns': ['continuous', 'binary']})
    assert np.isnan([measured['levels_median'], measured['levels_max']]).all()


@pytest.mark.slow
def test_the_schema_check_fails_only_on_its_named_gaps() -> None:
    """A size limit fails when more real tables lie beyond it than flat.OUTSIDE_SHARE,
    and an axis of the type mix and the levels when its distance to the drawn schemas
    exceeds flat.SCHEMA_DISTANCE.
    """
    real = pd.read_csv(flat.REAL)
    certifying = real[real['part'] == 'certifying']
    schemas = flat.measure_real_schemas(certifying)
    failing = set()
    outside = flat.find_outside(schemas['rows'], schemas['design_columns'])
    for limit, beyond in outside.items():
        if beyond.mean() > flat.OUTSIDE_SHARE:
            failing.add(limit)
    inside = schemas[certifying['stratum'] == 'inside']
    drawn = flat.draw_schemas()
    rng = np.random.default_rng(flat.SEED)
    # the distances alone, without their null
    comparison = realism.distances(inside[flat.MIX].to_numpy(), drawn[flat.MIX].to_numpy(), rng, 0)
    for axis, distance in zip(flat.MIX, comparison.statistic):
        if distance > flat.SCHEMA_DISTANCE:
            failing.add(axis)
    assert failing == set(NAMED_GAPS['schema'])


# =====================================================================================
# the content check
# =====================================================================================


@pytest.mark.slow
def test_the_bias_and_the_dispersion_fail_only_on_their_named_gaps(
    judged: realism.Judgments,
) -> None:
    """An axis that fails outside the list is a new gap.
    A listed axis that passes both has closed its gap and leaves the list, but one that turns
    undetermined stays.
    """
    verdicts = np.stack([judged.bias.verdict, judged.dispersion.verdict])  # (2, p)
    axes = np.array(flat.AXES)
    failing = set(axes[(verdicts == 'fail').any(axis=0)])
    passing = set(axes[(verdicts == 'pass').all(axis=0)])
    named = set(NAMED_GAPS['content'])
    assert failing - named == set()
    assert named & passing == set()


@pytest.mark.slow
def test_the_diversity_and_the_fidelity_fail_only_as_named_gaps(
    judged: realism.Judgments,
) -> None:
    """A measure outside the list has to pass.
    A listed measure that passes has closed its gap and leaves the list, but one that turns
    undetermined stays.
    """
    passing = set()
    for measure in ('diversity', 'fidelity'):
        if getattr(judged, measure).verdict.tolist() == ['pass']:
            passing.add(measure)
    named = set(NAMED_GAPS['joint'])
    assert named & passing == set()
    assert named | passing == {'diversity', 'fidelity'}
