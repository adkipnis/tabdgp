"""Checks the outside check's skills on tables whose y follows a known rule.
Run by hand from the repository root:

    uv run pytest experiments/realism/test_skill.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# skill.py is a script's module, not a package's
sys.path.insert(0, str(Path(__file__).parent))

from skill import measure_skills

from tabdgp.column import Column, ColumnType
from tabdgp.covariates import Covariates
from tabdgp.outcome import Outcome

ROWS = 300


@pytest.fixture(scope='module')
def x() -> np.ndarray:
    return np.random.default_rng(1).standard_normal((ROWS, 2))


def _measure(x: np.ndarray, y: np.ndarray, type: ColumnType) -> list[float]:
    """The linear model's skill and the forest's."""
    covariates = Covariates.from_pandas(pd.DataFrame({'a': x[:, 0], 'b': x[:, 1]}), factors=[])
    levels = 2 if type == 'binary' else None
    column = Column(type=type, levels=levels, role='outcome')
    outcome = Outcome(columns={'y': y.astype(column.dtype)}, metadata={'y': column})
    return measure_skills(covariates, outcome, seed=3).tolist()


def test_both_models_predict_a_linear_y(x: np.ndarray) -> None:
    linear, forest = _measure(x, x[:, 0] + x[:, 1], 'continuous')
    assert linear > 0.95
    assert forest > 0.7


def test_only_the_forest_predicts_an_interaction(x: np.ndarray) -> None:
    """y is 1 where both covariates have one sign, so neither relates to y alone."""
    linear, forest = _measure(x, x[:, 0] * x[:, 1] > 0, 'binary')
    assert linear == pytest.approx(0.5, abs=0.1)
    assert forest > 0.9


@pytest.mark.parametrize(('type', 'chance'), [('continuous', 0.0), ('count', 0.0), ('binary', 0.5)])
def test_no_model_predicts_a_y_without_relation(
    x: np.ndarray, type: ColumnType, chance: float
) -> None:
    """The predictions are out of fold, so an overfitted forest gains nothing."""
    drawn = np.random.default_rng(2).poisson(4, ROWS)
    y = drawn % 2 if type == 'binary' else drawn
    assert max(_measure(x, y, type)) < chance + 0.1


def test_a_skill_reads_the_order_of_a_continuous_y_not_its_scale(x: np.ndarray) -> None:
    y = x[:, 0] + x[:, 1]
    assert _measure(x, np.exp(y), 'continuous') == pytest.approx(_measure(x, y, 'continuous'))


def test_a_binary_y_with_fewer_than_10_rows_in_a_class_has_no_skill(x: np.ndarray) -> None:
    for ones, missing in ((9, True), (10, False)):
        y = np.arange(ROWS) < ones
        assert np.isnan(_measure(x, y, 'binary')).tolist() == [missing, missing]
