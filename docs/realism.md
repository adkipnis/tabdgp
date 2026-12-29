# Realism checks

Slow tests compare the tables a preset draws with real tables of its kind, so a change to a
default shows whether the draws move toward the real tables or away from them.
Realism always means realism on the statistics we chose, and a downstream ablation remains the
final test ([ADR 0008](adr/0008-summary-vectors-compared-on-ranks.md)).
They check the flat preset so far, and run by `uv run pytest -m slow` in a few minutes on a laptop.
[ADR 0009](adr/0009-a-schema-proof-and-a-content-proof.md) gives the design and its alternatives.

## Real tables

- **Source:** the flat sample of mixedbench 1.0.18.
- **Measure:** one summary vector per table by `tabdgp.summary`, for real and drawn tables alike.
- **Split:** half the sources to fit the hyperprior on and half to check it, by a fixed seed.
- **Checked:** the tables of the second half whose sizes the defaults draw.

[`flat.py`](../experiments/realism/flat.py) measures the real tables once and commits their
vectors, so the tests run without mixedbench.

## Schema

A table's schema is its sizes, each column's type and its number of levels.

- **Sizes:** a limit fails if more than 2 % of the real tables lie beyond it.
- **Type mix and levels:** an axis fails if its distance to 1,000 drawn schemas exceeds 0.1 on
  the pooled ranks.

## Content

For each real table, TabDGP draws 39 tables at its schema and compares the real table with them
on every axis.

The ranks ask whether the real tables stand out among their draws.
A real table lies outside on an axis if it lies below or above all of its draws, which happens
to 2 in 40 tables if each real table is just one more draw.
An axis fails if more tables lie outside than the quantile 1 - 0.01/p of Binomial(t, 0.05), for
t tables and p axes.

The fidelity asks whether the draws stray from every real table.
A table's reach is its mean distance to the 5 nearest real tables of other sources, with each
axis ranked among them.
A draw counts if its reach is at most its real table's.
The fidelity is the share of draws that count, minus 0.5.
It has to be at least -0.25, and a calibrated generator scores 0.

## Controls

- **Negative:** independent covariates (`dependence='none'`) fail the ranks on every relation
  between columns that enough tables show to fail, or the gates are too loose.
- **Positive:** a drawn table in a real table's place passes every gate, or the gates are too
  strict.

While the defaults fail the relations too, the negative control cannot tell them from
independent covariates.

## Named gaps

An axis the defaults fail for a known reason is a named gap, listed with its reason in
[`test_realism_flat.py`](../tests/test_realism_flat.py).
The test breaks when an axis outside the list fails, and also when a listed axis passes, so the
list can only shrink.
[`flat.ipynb`](../experiments/realism/flat.ipynb) gives the numbers behind each reason.

No axis measures count covariates, since a real column of numbers is read as continuous, or how
well the covariates predict y together.

## Limits

- **Power:** the ranks catch gross gaps only, and real tables 10 % wider than their draws are
  caught with a power of 0.02 on a normal axis.
- **Floor:** the fidelity moves by about 0.05 with the number of neighbors, so its floor is not read
  more finely.
- **No top:** draws crowded into the dense part of the real tables put more real tables at
  the fidelity's top, but the ranks fail them at the same dose
  ([#102](https://github.com/adkipnis/tabdgp/issues/102)), so the fidelity has no gate there.
- **Combinations:** draws sorted to rise and fall together on every axis pass every gate the
  defaults pass.

## Changing a gate

The gates, the seeds and the split live in [`flat.py`](../experiments/realism/flat.py), and they
change like a default, with an issue first.
