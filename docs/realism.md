# Realism checks

Slow tests compare the tables a preset draws with real tables of its kind, so a change to a
default shows whether the draws move toward the real tables or away from them.
Realism always means realism on the statistics we chose, and a downstream ablation remains the
final test ([ADR 0008](adr/0008-summary-vectors-compared-on-ranks.md)).
They check the flat preset so far, and run by `uv run pytest -m slow` in a few minutes on a laptop.
[ADR 0009](adr/0009-a-schema-check-and-a-content-check.md) gives the design and its alternatives.

## Real tables

- **Source:** the flat sample of mixedbench 1.0.22.
- **Measure:** one summary vector per table by `tabdgp.summary`, for real and drawn tables alike.
- **Axes:** the statistics of a summary vector, [chosen on real tables alone](../experiments/realism/axes.ipynb).
- **Column types:** a column of numbers is continuous, unless mixedbench declares it a count or an
  ordered scale.
- **Split:** half the sources to fit the hyperprior on and half to check it, by a fixed seed.
- **Checked:** the tables of the second half, except one that is too large to draw.

[`flat.py`](../experiments/realism/flat.py) measures the real tables once and commits their
vectors, so the tests run without mixedbench.

## Schema

A table's schema is its sizes, each column's type and its number of levels.

- **Sizes:** a limit fails if more than 2 % of the real tables lie beyond it.
- **Type mix and levels:** an axis fails if its distance to 1,000 drawn schemas exceeds 0.1 on
  the pooled ranks.

## Content

For each real table, TabDGP draws 99 tables at its schema.
Four measures compare the real table with its draws, and each is 0 if the draws are as good as the
real table itself.
They are read in this order:

| measure | read on | asks | fails |
|---|---|---|---|
| bias | each axis | are the draws too low or too high? | below -0.10 or above 0.10 |
| dispersion | each axis whose bias does not fail | are the draws too narrow? | below -0.10 |
| diversity | all axes whose bias does not fail, at once | are the draws crowded? | below -0.10 |
| fidelity | all axes at once | do the draws lie far from every real table? | below -0.10 |

- **Verdict:** a measure has a 95 % interval from resampled sources. It fails if the whole interval
  lies beyond the limit, passes if the whole interval lies within it, and is undetermined
  otherwise.
- **Rare axes:** an axis that fewer than 30 real tables show is undetermined, since even a perfect
  generator would fail there too often.
- **Neighbors:** the diversity and the fidelity read the 3 nearest tables.
- **What -0.10 means:** on all 44 axes, the diversity gets there with draws about 0.9 times as wide as
  the real tables, and the fidelity with draws 1.25 to 1.5 times as wide
  ([#114](https://github.com/adkipnis/tabdgp/issues/114)).
- **Two presets:** their diversities are read on different axes. To compare them, measure both on the
  axes whose bias fails for neither, and report the difference with its interval but without a verdict.

The axes of count columns are read on the columns that mixedbench declares as counts.
The defaults draw no count covariate, so these axes test the count columns that a schema states.

## Validation

- **Measures:** each reacts to its own faults, planted in real tables, and
  [rarely fails a perfect generator](../experiments/realism/measures.ipynb).
- **Arms:** independent covariates (`dependence='none'`) fail the bias on the relations, and real
  tables in place of the draws [pass as expected](../experiments/realism/flat.ipynb).
- **Outside check:** two models predict y about as well as the axis `y_relation` suggests, on real
  tables and on draws. The axes therefore miss little that these models notice about y.

## Named gaps

An axis, a limit of the sizes or a joint measure (the diversity, the fidelity) that the defaults
fail for a known reason is a named gap, listed with its reason in
[`test_realism_flat.py`](../tests/test_realism_flat.py).
A reason found only after the run is marked as such, since it is weaker evidence.

- **New gap:** the test breaks when anything outside the list fails.
- **Closed gap:** the test breaks when a listed gap passes, so the list can only shrink. A gap that
  turns undetermined stays.

[`flat.ipynb`](../experiments/realism/flat.ipynb) shows the main reasons with an example each, and
[`flat-report.csv`](../experiments/realism/flat-report.csv) holds the numbers of every axis.

## Limits

- **Undetermined axes:** many axes neither pass nor fail, even if real tables stand in for the
  draws.
- **Shift or width:** the dispersion is read unless the bias fails, so a shift that the bias cannot
  confirm may read as too narrow.
- **Number of axes:** the same fault moves the diversity and the fidelity farther on more axes, but
  their tolerance stays the same ([#115](https://github.com/adkipnis/tabdgp/issues/115)).
- **Two-sample test:** it is reported and gates nothing, since
  [other studies](adr/0009-a-schema-check-and-a-content-check.md#considered-options) could tell every
  simulator from real tables.
- **Combinations:** the fidelity hardly sees draws that rise and fall together too tightly on every
  axis ([#102](https://github.com/adkipnis/tabdgp/issues/102)).

## Changing a gate

They change like a default, with an issue first.

- **Content check:** the tolerance, the neighbors and the limit of 30 tables live in
  [`realism.py`](../src/tabdgp/realism.py).
- **Schema check:** its gates live in [`schema.py`](../experiments/realism/schema.py), and the
  seeds, the split and the number of draws in [`flat.py`](../experiments/realism/flat.py).
