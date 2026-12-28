---
status: accepted
date: 2026-11-17
---

# 0009 - A schema check and a content check

The fidelity checks (the tests that compare generated and real tables) certify a preset's defaults against a set of real tables.
One module measures any table, real or generated, into its summary vector.
The schema check compares the real tables' sizes, type mix and levels with the hyperprior's fields.
The content check draws 39 datasets at each real table's schema and ranks the real table among them on every axis.
A preset passes on recall and a floor on precision, and two controls check these gates.
The two-sample test is reported.
The flat preset is certified first, then the grouped one.

## Decisions

### The summary vector

1. One module in `src/` measures a table into its summary vector:
   - it measures `Covariates` and an `Outcome`, so a real table enters through `Covariates.from_pandas`.
   - it measures the real and the generated tables alike.
   - `src/` imports nothing downstream. A script in `experiments/` loads the real tables, measures them once per pinned version of their source and commits their summary vectors.
2. The axes (one summary statistic each) describe one column, the relations among covariates, y alone, and y with the covariates:
   - they were chosen from 99 candidates on the real tables of the fitting part. No generated table and no fidelity score had a say (#109).
   - an axis had to be shown by at least 30 tables, vary between them, be reliable, react to a planted fault, ignore harmless changes and differ from the axes already kept.
   - the sizes are not axes. The draws share their real table's sizes, and the schema check compares them.
   - the grouping and y's relation to the groups get axes of their own with the grouped checks.
   - a table that cannot show an axis (e.g. a count column's statistic) leaves it missing.
   - an axis stays even if the generator cannot reach the real tables on it. It is then a named gap.
   - the statistics of missing values wait until the generator draws missing values.
3. y is measured like every other column, on axes of its own:
   - it gets statistics of a column of its type, its largest relation with a covariate and, in the grouped checks, its between-group share per factor.
   - ranks, nearest neighbors and linear algebra may measure a table, but a tuned or trained model may not.

### The two checks

1. A table's schema is its sizes (rows, design columns, factors, groups per factor, nested or crossed), each column's type and its number of levels, y's included.
2. The schema check compares the real tables' schemas with the hyperprior's fields:
   - the sizes are drawn coverage-first (ADR 0004), so the check asks only whether each real table's sizes can be drawn.
   - the type mix and the levels are compared with those of 1,000 drawn tables, by their distance per axis (ADR 0008).
3. The content check draws 39 datasets per real table, each at that table's schema:
   - an override of `Scm` states each column's type and its levels.
   - on every axis, the real table is ranked among its 39 draws (see Talts et al., 2020).
   - a real table's y is the response of its first documented model, if it has one.

### The gates

1. Recall is the share of real tables that lie outside the range of their draws, per axis:
   - if a real table is just one more draw, it lies outside its 39 draws in 2 of 40 cases (5 %). The gate adds a tolerance for the sampling noise.
   - the mean rank is reported. It is 0.5 when the draws are centered on the real tables.
   - an axis that fails is a named gap, which the test lists by name. The list may only shrink.
2. Precision ranks each real table among its 39 draws on one axis, the reach, and averages the ranks:
   - a table's reach is its mean distance to the 5 nearest real tables from other sources.
   - on each axis, a table is coded by its percentile among the real tables from other sources.
   - the distance between two tables is the mean gap between their codes. An axis that only one of them shows costs 1, and an axis that neither shows costs 0.
   - a real table's rank is the share of its draws whose reach is at most its own. Precision is therefore the share of generated tables that are at least as close to the real tables as their own real table.
   - a calibrated generator scores 0.5, because a real table and its 39 draws are then exchangeable.
   - the floor is 0.25. A generator reaches it if half of its tables are realistic and the other half lie far from every real table.
   - recall counts only the real tables outside their draws, so it never fails a generator that is too wide. The floor is the gate that does.
   - precision has no gate at its top, where a real table reaches farther than every one of its draws. A generator that crowds its draws into the dense part of the real tables puts more tables there, but recall fails it too (option 12).
   - precision is never maximized.
3. The negative control shows that the gates are not too loose. It runs the check on tables that lack a structure, and the check has to fail there:
   - `dependence='none'` has to fail on the relations between columns. A relation is left out if too few real tables show it to fail the gate.
   - a flat table with group labels assigned at random has to fail on the grouping.
   - it is judged by recall alone. The floor on precision does not have to reject it.
4. The positive control shows that the gates are not too strict. It replaces each real table by a table drawn from the defaults at its schema, and the check has to pass there:
   - such a table is just one more draw of the generator.
   - it has to pass recall on every axis, the named gaps included, and the floor on precision.
5. The two-sample test (C2ST) and the distances are reported, beside the same statistics between two halves of the real tables. Precision is also reported at 3 and 10 neighbors, to show whether a verdict depends on the choice of 5.
6. The real tables are split by their source into a part the hyperprior is fitted on and a part that certifies it. The split has a fixed seed.
7. A gate, a seed, the split and the list of named gaps change like a default, with an issue first.

### The order

1. The flat preset is certified first, on a sample of real flat tables, and the grouped preset after it on the registry (MixedBench's list of real grouped tables and their documented models).
2. A later kind of table (survival, item response) brings its own set of real tables and runs the same two checks.
3. TabICL v2's prior runs through the flat checks as a reported reference, from `experiments/`.

## Considered options

| question | chosen | rejected |
|---|---|---|
| the claim | recall, a precision floor, two controls | recall alone, a C2ST gate, a bar from the first run |
| the measuring code | TabDGP's own, for both samples | MixedBench's measurer, a copy of it |
| the unit | one vector per dataset | rows per column beside it |
| y's statistics | a column's | a linear R², a refit by lme4 |
| the pairing | the schema | the sizes alone |
| the size defaults | read off the fields | read off drawn tables |
| recall | paired ranks | a pooled band |
| a model's y | outside the fidelity checks | a check of its own |
| precision | the reach, compared within a pair | a real table among the neighbors, improved precision, density, α-precision, one threshold |
| the reach's distance | percentiles among the real tables, every axis alike, 5 neighbors | pooled ranks, a weight per block, a robust scale, Mahalanobis |
| the floor | 0.25 | the noise below 0.5 |
| precision's top | no gate | a count of the tables at the top, a ceiling on the mean |
| the choice of axes | checks on real tables alone, fixed before the run | an axis per issue, the simulator's faults |

1. **The claim:**
   - Recall alone is loose on a column's shape, since a wide mix of marginals contains every real table there.
   - A classifier separates every prior from real tables. Three searches over TabICL's prior kept its area under the curve above 0.95 (see Mind the Gap?, arXiv 2605.06343).
   - A prior rebalanced toward the feature correlations of real tables lost accuracy downstream (see Mitra-v2, arXiv 2609.04540, appendix C). Precision therefore gets a floor and no target.
   - A bar set from the first run only certifies that nothing got worse.
2. **The measuring code:**
   - MixedBench's measurer needs a registry row and a grouped table, so it cannot measure a set of flat, survival or item-response tables.
   - A copy has to reproduce the registry's measured files, which float32 columns and a second coding make fragile.
   - With one measure for both samples, no two implementations have to agree.
3. **The unit:**
   - The columns of one dataset are not independent, so a null over rows per column would not hold.
   - The maximum keeps a quirk that sits in one column of several.
4. **y's statistics:**
   - A linear R² is a model's statistic, and the SCM's y is drawn without a model.
   - A refit by lme4 (R's package for mixed models by maximum likelihood) repeats the between-group share as an estimate. It adds only lme4's behavior, which matters for a GLMM's y.
5. **The pairing:**
   - Most statistics depend on the sizes, so unpaired draws would test the sizes.
   - A type mix drawn anew per draw leaves the axes of a type missing at random, which adds noise to every comparison.
   - The type mix is compared directly, as shares.
6. **The size defaults:**
   - A real table's sizes are read off the table, and the hyperprior's off its fields, so no table has to be drawn.
7. **Recall:**
   - A pooled band (ADR 0008's containment) shows only a generator that is too narrow.
   - A paired rank shows both: too narrow leaves more than 5 % outside, and too wide piles the ranks in the middle.
   - The scale-draw experiment ranked each registry fit among 39 refits in the same way (#77).
8. **A model's y:**
   - A model's priors are coverage-first and never fitted (ADR 0006), and the scale-draw experiment already compared them with the registry's fits (#77).
9. **Precision:**
   - The share of generated tables with a real table among their nearest neighbors rises when the generator is too wide. In many dimensions the real tables lie in the middle of the generated ones (see Khayatkhoei and AbdAlmageed, 2023).
   - Improved precision has no known value for a calibrated generator, and its value changes with the number of axes (see Naeem et al., 2020). Its floor could only be read off a run.
   - Density has an expected value of 1, but it is unbounded and noisy at a few hundred tables (see Naeem et al., 2020).
   - α-precision needs an embedding that is trained on the real tables (see Alaa et al., 2022).
   - One threshold for all tables is set by the oddest real tables, so a wide generator passes it at a common schema (see Mind the Gap?, arXiv 2605.06343).
   - The few hundred real tables lie far apart. That lengthens a real table's reach as much as its draws', so their comparison is unaffected.
   - Tables from one source resemble each other, and a generated table has no such sibling. A table's own source is therefore left out.
   - The calibrated value of 0.5 holds for any distance and any number of neighbors, so both were chosen on the measured tables (option 10).
10. **The reach's distance:**
    - The candidates were compared on the real flat tables inside the default sizes and on simulated tables with a known fault, by checks that were fixed before the run (#97, `experiments/fidelity/distance.py`). The score of the defaults was not among the checks.
    - Ranks pooled over real and generated tables (ADR 0008) take their scale from the generator, which supplies 39 of 40 tables. A real table's code moved by 0.12 on average between two generators, so they were not measured on one scale.
    - Percentiles among the real tables from other sources are the same for every generator. The two codings agree on 4 of a table's 5 neighbors and differ in the size of the gaps.
    - A weight per block of axes counts y's 21 axes as much as the relations' 12. It scored like the equal weight per axis and needs a list of blocks.
    - A robust scale per axis with a Euclidean distance is the design of Structural Coverage (arXiv 2609.06912). One heavy-tailed axis then decides the distance, and `dependence='none'` scored 0.52 against 0.54 for the defaults.
    - A Mahalanobis distance needs a covariance, but most tables lack whole blocks, so it exists only pairwise and is indefinite. It was not sharper, and the score of the defaults moved from 0.36 to 0.57 with the shrinkage and the cost of a missing axis.
    - With 1 to 50 neighbors, and with the mean, the median or the largest of their distances, `dependence='none'` always scored below the defaults. More neighbors react more to a generator that is too wide and less to weakened relations, and 5 react to both. The mean reacted at least as much as the other two. 5 neighbors are also the choice of Naeem et al. (2020) and of Mind the Gap?.
11. **The floor:**
    - The defaults are matched to real tables and then widened, so they are wider than the real tables on purpose. A floor at the noise below 0.5 would reject them.
    - Below 0.25 most of a training corpus could be unlike real tables. That half of the tables suffices is a judgment.
    - The number of neighbors and the summary of their distances move a score by about 0.05, so the floor is not read more finely than that.
    - A table with independent covariates still resembles real tables in its sizes, its columns' shapes and y. `dependence='none'` scored 0.28 and 0.31 on the two parts, which is why a control is judged by recall.
    - The floor has no named gaps. If a preset's defaults score below it, the defaults change or the floor does (decision 7 of the gates).
12. **Precision's top:**
    - A generator that crowds its draws into the dense part of the real tables shortens their reaches, so the real tables in the sparse parts rank at the top. The mean rank cannot show it, by a floor or a ceiling, since tables at the bottom offset those at the top.
    - TabICL v2's prior puts 70 of 347 certifying tables at the top, against about 9 by chance, but it fails recall on 6 axes beyond the named gaps.
    - The rejected gate counted the tables at the top. Its tolerance of 16 tables is the 99 % quantile of Binomial(347, 1/40).
    - The gate was tested on draws of the defaults crowded at known doses. Of 2,000 draws per real table, 39 were picked with weight exp(−γ × reach). Each reach was measured to the tables of the fitting part, and the doses were fixed before the run (#102, `experiments/fidelity/crowding.py`).
    - The count first exceeded 16 at γ = 100, where recall already failed 5 axes beyond the named gaps. No dose passed recall and failed the count, so the gate would add nothing.
    - A table of the defaults in each real table's place put at most 15 tables at the top in 100 sets, so the tolerance would have held.
13. **The choice of axes:**
    - Axes added issue by issue are never checked against each other. 38 of the 83 axes that grew this way could not fail on the fitting part's tables (#109).
    - The defaults are later fitted to the axes. Axes chosen by the simulator's faults would let the generator help choose how it is judged.

## Consequences

- **Blind spot:** no axis reads how well the covariates predict y together, so it is not a named gap.
- **The population:** the axes depend on the real tables they were chosen on. The same checks on 45 tables of TabArena kept 25 axes, 14 of them among the 44. Of the other 30, 26 were shown by too few of its tables to be tested. TabArena also kept 11 axes that failed on the flat sample, most of them shares of outliers, zeros or values at a bound (#109).
- **Not monotone:** `not_monotone_p90` breaks ties by the order of the rows, so shuffling them moves it in 6 % of the flat sample's tables and in 18 % of TabArena's.
- **Combinations of the axes:** the defaults' draws, sorted on every axis so that they rise and fall together, pass every gate that the defaults pass (#102). Recall reads each axis alone, and precision scored them 0.50, the value of a calibrated generator.
- **The stated columns:** the override is public, since a study with a fixed design (e.g. a power analysis) states its columns too (#91).
- **`fidelity`:** gains the paired ranks and the precision. Its containment stays for two unpaired samples.
- **A reference for the grouped checks:** no public prior draws grouped tables. PluRel (arXiv 2602.04029) draws relational databases, whose child table joined to its parent is a grouped table.
- **Consistency checks only:** the gates are not a claim of realism (ADR 0008), and a downstream ablation remains the final test.
- **Left to the spec (#89):** the tolerance on recall and the schema check's bars.
