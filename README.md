<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/adkipnis/tabdgp/main/docs/logo/tabdgp-dark.png">
    <img alt="TabDGP" src="https://raw.githubusercontent.com/adkipnis/tabdgp/main/docs/logo/tabdgp.png" width="350">
  </picture>
</h1>

[![CI](https://github.com/adkipnis/tabdgp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adkipnis/tabdgp/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tabdgp)](https://pypi.org/project/tabdgp/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23322845.svg)](https://doi.org/10.5281/zenodo.23322845)

A data-generating process (DGP) for grouped and flat tables.

TabDGP simulates tabular datasets from a random structural causal model (SCM) and aims to
reproduce the quirks of real data. Each table comes with the graph and the settings that
generated it.

> **Alpha.** The SCM's defaults are round guesses. `Glmm`'s defaults are tuned against real tables.

## Highlights

- **Grouped or flat tables:** 1 - 3 grouping factors, nested or crossed, with 2 - 400 groups each (or none under `Scm.flat()`).
- **Dependent covariates:** Dependence is induced by the DAG sampled structure. `dependence='none'` uses marginals instead.
- **Model-free outcome:** `y` is the SCM's last node; continuous, binary, categorical, ordered or
  count.
- **Model-based outcome:** `model_outcome` draws `y` from a generalized linear mixed model (GLMM) and returns its priors and parameters.
- **Likelihoods:** Gaussian, Bernoulli, Poisson, Student-t, negative binomial, latent-noise
  Bernoulli, gamma and beta are supported.
- **Stated columns:** `columns` and `outcome_column` fix each column's type and levels, `y`'s
  included, so a draw can match a real table's schema.
- **Your covariates:** `Covariates.from_pandas` reads a table for `model_outcome`, which gives
  semi-synthetic data for oracle tests.
- **Reproducibility:** a dataset is a pure function of its key (a seed and an index) and the
  hyperprior.
- **Checked against real tables:** slow tests compare `Scm.flat()`'s draws with real flat tables,
  as [consistency checks with a list of known gaps](https://github.com/adkipnis/tabdgp/blob/main/experiments/realism/flat.ipynb).

## Install

```
pip install tabdgp
```

Before 1.0, a release may change the dataset a key draws.

## Quickstart

```python
from tabdgp import Scm, draw_dataset

scm = Scm.grouped(rows=100, design_columns=5)
dataset = draw_dataset(seed=0, index=0, scm=scm)  # the key: a seed and an index
unit = dict(zip(dataset.graph.names, dataset.graph.unit))  # per row, or per group of a factor
for name, column in dataset.metadata.items():
    values = dataset.columns[name][:3].round(2)
    print(f'{name:2} {column.type:11} per {unit[name]:3} {values}')
```

```text
g0 categorical per g0  [4 5 2]
g1 categorical per g1  [ 6 22 29]
g2 categorical per g2  [7 7 5]
x0 binary      per row [1 0 1]
x1 binary      per row [0 1 0]
x2 continuous  per g2  [1.77 1.77 2.66]
x3 binary      per row [0 0 1]
x4 binary      per g2  [0 0 1]
y  continuous  per row [0.76 0.62 0.93]
```

An outcome `y` can also be sampled based on a model and the table's covariates.
The built-in `Glmm` model also returns the drawn ground-truth parameters.

```python
import pandas as pd

from tabdgp import Covariates, Glmm, model_outcome

table = pd.DataFrame(
    {
        'school': ['a', 'a', 'a', 'b', 'b', 'b', 'c', 'c', 'c'],  # the grouping factor
        'age': [11.2, 12.5, 10.8, 13.1, 11.9, 12.2, 10.5, 12.8, 11.4],  # floats: continuous
        'female': [1, 0, 1, 1, 0, 0, 1, 0, 1],  # two values: binary
        'books': [3, 10, 0, 25, 7, 2, 14, 5, 8],  # integers: continuous too
    }
)
covariates = Covariates.from_pandas(table, factors=['school'])
outcome = model_outcome(seed=0, index=0, covariates=covariates, model=Glmm(family='gaussian'))
for term, beta in zip(outcome.fixed_terms, outcome.parameters.beta):
    print(f'{term:9} {beta:5.2f}')
```

The ground-truth fixed effects:
```text
intercept  2.63
age       -0.00
female     0.01
books      0.30
```

## Planned

- **Quirk axes:** group confounding, rare levels, ties, bounds, near dependence and more.
- **A fitted hyperprior:** the grouped preset fitted to
  [MixedBench](https://github.com/adkipnis/mixedbench)'s real tables, and any preset to a batch of
  datasets, scored by `tabdgp.realism` (`tabdgp[realism]`).
- **Time and treatment:** within-group time and a binary treatment.

## Contributing

Issues and pull requests are welcome; see
[`CONTRIBUTING.md`](https://github.com/adkipnis/tabdgp/blob/main/CONTRIBUTING.md).

## License

[Apache-2.0](https://github.com/adkipnis/tabdgp/blob/main/LICENSE).
