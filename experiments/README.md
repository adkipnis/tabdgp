# Experiments

These are the studies on which a design decision rests, or which are reported elsewhere.
In each directory, a script writes its outputs and the notebook of the same name reads them.

Reproducibility: A rerun from the repository root matches them at the commit on which they were run originally.

Outdated rows: `realism/flat-report.csv` holds the two-sample test (`c2st`, `c2st_p`) and the p-values of the distances (`distance_p`, `schema_distance_p`) from before [#114](https://github.com/adkipnis/tabdgp/issues/114), which took the tables of one source as independent. Please don't use them. The study runs again after [#115](https://github.com/adkipnis/tabdgp/issues/115).

| experiment | question | finding |
|---|---|---|
| [`scale-draw/simulated`](scale-draw/simulated.ipynb) | Which scale draw keeps a mixed model's explained variance and saturation stable as the design grows: the joint draw, R2D2M2 or stated scales? | Only the joint draw: [R2D2M2 and stated scales let the marginal R² climb with the number of columns](https://github.com/adkipnis/tabdgp/issues/76), and stated scales saturate the logit and log links more with every column. |
| [`scale-draw/registry`](scale-draw/registry.ipynb) | Which scale draw covers the variance partition of MixedBench 1.0.13's grouped tables, refitted by lme4 on their designs: the joint draw at its defaults, R2D2M2 or stated scales? | Only the joint draw: [R2D2M2 and stated scales explain more than real tables on the logit link](https://github.com/adkipnis/tabdgp/issues/77), and every draw misses the log link and the real fits' singular and saturated shares. |
| [`realism/axes`](realism/axes.ipynb) | Which statistics of a table are fit to compare real and synthetic tables, i.e. vary across real tables, agree between two halves of a table, react to a planted fault and ignore harmless changes? | 44 of 99 candidates: [they cover every column type, the relations among covariates and those with the outcome](https://github.com/adkipnis/tabdgp/issues/109). TabArena shows most of them on too few tables to replicate them. |
| [`realism/measures`](realism/measures.ipynb) | Are the bias, the dispersion, the diversity and the fidelity sensitive to known faults planted in real tables, and invariant otherwise? | They are: [each measure reacts to its own faults in every split at the largest dose](https://github.com/adkipnis/tabdgp/issues/111). A perfect simulator rarely fails, but many statistics stay undetermined. |
| [`realism/flat`](realism/flat.ipynb) | How realistic are the flat tables that `Scm.flat()` draws at its defaults, compared with the real tables of MixedBench 1.0.22 by the chosen statistics and measures? Do these miss anything that a prediction model would notice? | Not realistic yet: [the defaults fail on 23 of 44 statistics, on the diversity and on the fidelity](https://github.com/adkipnis/tabdgp/issues/112). They lack rounded numbers, over-dispersed counts, balanced levels and exact dependence. The statistics miss little that two prediction models notice about the outcome. |
