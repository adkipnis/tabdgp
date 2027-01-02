"""The column module's seams: what a Column guarantees on its own, and the units of a Grouping."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from tabdgp.column import Column
from tests.fixtures.build import grouping_of

ALPHA = {'level_alpha': 1.0}


def test_a_column_type_outside_the_five_fails() -> None:
    """metabeta's encoder branches on the type, so a sixth would pass through unencoded."""
    with pytest.raises(ValidationError):
        Column(type='integer')


CONTRADICTING_LEVELS = [
    pytest.param('continuous', 3, id='a continuous column with levels'),
    pytest.param('binary', 3, id='a binary column of three levels'),
    pytest.param('binary', None, id='a binary column without levels'),
    pytest.param('categorical', 2, id='a categorical column of two levels'),
    pytest.param('ordered', 2, id='an ordered column of two levels'),
    pytest.param('categorical', None, id='a categorical column without levels'),
    pytest.param('count', 3, id='a count column with levels'),
]


@pytest.mark.parametrize(('type', 'levels'), CONTRADICTING_LEVELS)
def test_levels_that_contradict_the_type_fail(type: str, levels: int | None) -> None:
    """Binary is exactly k = 2 and the other discrete types k >= 3, so the types never overlap."""
    with pytest.raises(ValidationError):
        Column(type=type, levels=levels)


CONTRADICTING_MARGINALS = [
    pytest.param(
        {'type': 'binary', 'levels': 2, 'marginal': 'lognormal'},
        id='a binary column with a marginal',
    ),
    pytest.param(
        {'type': 'count', 'marginal': 'lognormal', 'parameters': {'lognormal_sigma': 0.5}},
        id='a count with a continuous family',
    ),
    pytest.param(
        {'type': 'continuous', 'marginal': 'poisson', 'parameters': {'poisson_log_rate': 1.0}},
        id='a continuous column with the poisson marginal',
    ),
]


@pytest.mark.parametrize('fields', CONTRADICTING_MARGINALS)
def test_a_marginal_that_contradicts_the_type_fails(fields: dict) -> None:
    """A discrete column's values are its codes, so it has no marginal.
    A count's family is poisson, a continuous column's one of marginal_shares, which has no poisson:
    a Poisson sample cast to float32 would be a count typed as continuous.
    """
    with pytest.raises(ValidationError, match='marginal'):
        Column(**fields)


FOREIGN_PARAMETERS = [
    pytest.param(
        {'type': 'continuous', 'marginal': 'lognormal'}, {}, id='a lognormal without its sigma'
    ),
    pytest.param(
        {'type': 'continuous', 'marginal': 'normal'},
        {'lognormal_sigma': 1.0},
        id='a normal with a lognormal sigma',
    ),
    pytest.param({'type': 'binary', 'levels': 2}, {'beta_a': 2.0}, id='a binary with a beta shape'),
    pytest.param(
        {'type': 'continuous'}, {'lognormal_sigma': 1.0}, id='no marginal with a lognormal sigma'
    ),
    pytest.param(
        {'type': 'continuous'}, {'level_alpha': 1.0}, id='a continuous column with a concentration'
    ),
    pytest.param(
        {'type': 'categorical', 'levels': 3},
        {'level_alpha': 1.0, 'beta_a': 2.0},
        id='a categorical with a beta shape',
    ),
    pytest.param({'type': 'count', 'marginal': 'poisson'}, {}, id='a count without its log rate'),
    pytest.param(
        {'type': 'count', 'marginal': 'poisson'},
        {'poisson_log_rate': 1.0, 'level_alpha': 1.0},
        id='a count with a level concentration',
    ),
]


@pytest.mark.parametrize(('fields', 'parameters'), FOREIGN_PARAMETERS)
def test_parameters_other_than_the_columns_own_fail(fields: dict, parameters: dict) -> None:
    """A marginal's parameters are exactly its fields, a coded column's at most its concentration:
    a missing value hides a draw; an extra one claims a draw that played no part.
    """
    with pytest.raises(ValidationError):
        Column(**fields, parameters=parameters)


BARE = [
    pytest.param({'type': 'continuous'}, id='continuous'),
    pytest.param({'type': 'count'}, id='count'),
    pytest.param({'type': 'binary', 'levels': 2}, id='binary'),
    pytest.param({'type': 'categorical', 'levels': 3}, id='categorical'),
]


@pytest.mark.parametrize('fields', BARE)
def test_a_column_without_a_marginal_or_parameters_validates(fields: dict) -> None:
    """A model writes y without a marginal, and a real table's columns come with none;
    only a column a plan draws carries a marginal or a level concentration.
    """
    Column(**fields)


def test_an_unknown_marginal_family_fails_at_construction() -> None:
    """A family outside the catalog would otherwise fail only when the column is matched."""
    with pytest.raises(ValidationError):
        Column(type='continuous', marginal='gamma')


DESIGN_COLUMNS = [
    pytest.param(Column(type='continuous', marginal='normal'), 1, id='continuous'),
    pytest.param(Column(type='binary', levels=2, parameters=ALPHA), 1, id='binary'),
    pytest.param(Column(type='categorical', levels=5, parameters=ALPHA), 4, id='categorical'),
    pytest.param(Column(type='ordered', levels=3, parameters=ALPHA), 2, id='ordered'),
    pytest.param(
        Column(type='count', marginal='poisson', parameters={'poisson_log_rate': 1.0}),
        1,
        id='count',
    ),
]


@pytest.mark.parametrize(('column', 'design_columns'), DESIGN_COLUMNS)
def test_a_column_is_one_design_column_wide_without_levels_and_k_minus_1_with_them(
    column: Column, design_columns: int
) -> None:
    """The design-column budget counts metabeta's dummy coding: k levels take k − 1 columns.
    A count enters the design matrix as a continuous column.
    """
    assert column.design_columns == design_columns


OFF_BUDGET = [
    pytest.param(
        Column(type='categorical', levels=2, role='grouping_factor'),
        id='a grouping factor, whose codes index random effects',
    ),
    pytest.param(
        Column(type='categorical', levels=4, role='outcome', parameters=ALPHA),
        id='a categorical y, which the covariates predict',
    ),
]


@pytest.mark.parametrize('column', OFF_BUDGET)
def test_a_grouping_factor_or_the_outcome_is_0_design_columns_wide(column: Column) -> None:
    """The design matrix dummy codes the covariates alone, so the budget counts them alone."""
    assert column.design_columns == 0


def test_a_grouping_factor_with_fewer_than_2_levels_fails() -> None:
    """One group is no grouping; two are, so a factor need not be k >= 3 like a categorical."""
    with pytest.raises(ValidationError, match='1 levels'):
        Column(type='categorical', levels=1, role='grouping_factor')


@pytest.mark.parametrize(('type', 'levels'), [('binary', 2), ('ordered', 3)])
def test_a_grouping_factor_of_another_type_fails(type: str, levels: int) -> None:
    """Its codes are labels of groups, unordered at any m, so a factor is categorical even at 2."""
    with pytest.raises(ValidationError):
        Column(type=type, levels=levels, role='grouping_factor')


def test_a_marginal_on_a_grouping_factor_fails() -> None:
    """A factor's values are its codes, drawn by the size draw, never matched to a marginal."""
    with pytest.raises(ValidationError, match='marginal'):
        Column(type='categorical', levels=3, role='grouping_factor', marginal='normal')


@pytest.mark.parametrize('parameters', [ALPHA, {'size_alpha': 1.0, 'beta_a': 2.0}], ids=str)
def test_a_parameter_other_than_size_alpha_on_a_grouping_factor_fails(parameters: dict) -> None:
    """A factor draws only its sizes, so its level concentration or a shape would be a claim
    of a draw that played no part.
    """
    with pytest.raises(ValidationError, match='draws'):
        Column(type='categorical', levels=3, role='grouping_factor', parameters=parameters)


@pytest.mark.parametrize('role', ['covariate', 'outcome'])
def test_nests_in_on_a_covariate_or_the_outcome_fails(role: str) -> None:
    """Nesting relates grouping factors; any other column is at most constant within groups."""
    with pytest.raises(ValidationError, match='nest'):
        Column(type='categorical', levels=3, role=role, parameters=ALPHA, nests_in='g0')


def test_chain_follows_the_nesting_on_a_hand_built_grouping() -> None:
    """A node may read the units of its chain: g2 nests in g1, g1 in g0, g3 is crossed with all.

    The row is subordinate to every factor, so its chain holds them all.
    """
    grouping = grouping_of(
        [[0, 0, 1, 1], [0, 1, 2, 2], [0, 1, 2, 3], [0, 1, 0, 1]],
        nests_in=[None, 'g0', 'g1', None],
    )
    assert grouping.trace_chain('g0') == ['g0']
    assert grouping.trace_chain('g2') == ['g0', 'g1', 'g2']
    assert grouping.trace_chain('g3') == ['g3']
    assert grouping.trace_chain('row') == ['g0', 'g1', 'g2', 'g3', 'row']


# g1 nests in g0, which holds g1's groups 1 and 2 in group 0 and its groups 0 and 3 in group 1;
# g2 is crossed with both
NESTED = grouping_of(
    [[0, 1, 1, 0, 0, 1, 1, 0], [2, 0, 3, 1, 2, 0, 3, 1], [0, 1, 0, 1, 0, 1, 0, 1]],
    nests_in=[None, 'g0', None],
)


def test_broadcast_repeats_a_units_values_over_its_rows_on_a_hand_built_grouping() -> None:
    """A group's value is shared by its rows and by the subordinate groups within it,
    so a node is read at the row or at a subordinate unit of its chain.
    """
    at_g0 = np.array([10.0, 20.0])
    np.testing.assert_array_equal(NESTED.broadcast(at_g0, 'g0', 'g0'), [10, 20])
    np.testing.assert_array_equal(NESTED.broadcast(at_g0, 'g0', 'g1'), [20, 10, 10, 20])
    np.testing.assert_array_equal(
        NESTED.broadcast(at_g0, 'g0', 'row'), [10, 20, 20, 10, 10, 20, 20, 10]
    )
    at_g1 = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(NESTED.broadcast(at_g1, 'g1', 'row'), [3, 1, 4, 2, 3, 1, 4, 2])


OFF_CHAIN = [
    pytest.param('g2', 'g1', id='between crossed factors'),
    pytest.param('g1', 'g0', id='from a subordinate factor to a superior one'),
    pytest.param('row', 'g0', id='from the row to a factor'),
]


@pytest.mark.parametrize(('from_unit', 'to_unit'), OFF_CHAIN)
def test_broadcasting_out_of_a_units_chain_fails(from_unit: str, to_unit: str) -> None:
    """Off the chain, one target group spans several source groups and has no single value;
    the first row's would be returned without complaint and mean nothing.
    """
    with pytest.raises(ValueError, match=f'{from_unit}.*{to_unit}'):
        NESTED.broadcast(np.zeros(8), from_unit, to_unit)
