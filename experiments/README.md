# Experiments

This directory holds the studies behind TabDGP's design decisions and its realism checks.
To rerun a notebook, run this from the repository root:

```
uv run --group experiments --group registry --with nbconvert jupyter nbconvert --execute --to notebook --inplace experiments/<dir>/<name>.ipynb
```

The notebook reads the saved results of the script with the same name.

## Priors of mixed models

TabDGP draws the prior scales of a mixed model jointly from one budget for the explained variance.
We compare this joint prior with another budget-based prior and with independent scales.

### [`scale-draw/simulated`](scale-draw/simulated.ipynb)

- **Question:** Does the joint prior keep the share of variance explained by the fixed effects stable as columns are added?
- **Finding:** It does, unlike both alternatives, so we keep it.

### [`scale-draw/registry`](scale-draw/registry.ipynb)

- **Question:** Does the joint prior cover the explained variance of real grouped tables?
- **Finding:** It does for Gaussian and binary outcomes, but not for counts (and neither do the alternatives).

## Realism of simulated tables

We establish a way to quantify the realism of a simulator by comparing its tables against a set of real tables on a validated set of summary statistics (e.g. the median skewness of the continuous columns).

### [`realism/axes`](realism/axes.ipynb)

- **Question:** Which statistics are fit for this comparison?
- **Finding:** 44 of 99 candidates passed all checks. A second collection of real tables has enough tables to check 18 of them, and 17 pass there too.

### [`realism/measures`](realism/measures.ipynb)

- **Question:** Are our [four measures of realism](../GLOSSARY.md#the-realism-checks) sensitive to the faults that they are meant to detect?
- **Finding:** They are, on real tables with planted faults. But a simulator that doesn't fail is not necessarily realistic, as many statistics stay undetermined.

### [`realism/flat`](realism/flat.ipynb)

- **Question:** Are the tables that `Scm.flat()` draws by default realistic?
- **Finding:** They are not yet. They fail on 23 of 44 statistics (mostly on rounding and counts), and lie too close to each other and too far from the real ones.
