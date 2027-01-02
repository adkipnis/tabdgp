---
status: accepted
date: 2026-11-17
---

# 0009 - A schema check and a content check

The realism checks (the tests that compare generated and real tables) evaluate a preset's defaults against a set of real tables.
One module measures any table, real or generated, into its summary vector.
The schema check compares the real tables' sizes, type mix and levels with the hyperprior's fields.
The content check draws 99 datasets at each real table's schema and ranks the real table among them on every axis.
Four measures judge a preset: `bias` and `dispersion` on each axis, and `diversity` and `fidelity` on all axes at once.
Each is 0 if the draws are as good as the real table itself, and one tolerance judges them all.
These measures are validated on real tables alone, before they judge a preset.
The two-sample test is reported.
The flat preset is evaluated first, then the grouped one.

## Decisions

### The summary vector

1. One module in `src/` measures a table into its summary vector:
   - it measures `Covariates` and an `Outcome`, so a real table enters through `Covariates.from_pandas` and `Outcome.from_pandas`.
   - it measures the real and the generated tables alike.
   - `src/` imports nothing downstream. A script in `experiments/` loads the real tables, measures them once per pinned version of their source and commits their summary vectors.
2. The axes (one summary statistic each) describe one column, the relations among covariates, y alone, and y with the covariates (2026-12-28):
   - they were chosen from 99 candidates on the real tables of the fitting part. No generated table and no realism score had a say (#109).
   - an axis had to be shown by at least 30 tables, vary between them, be reliable, react to a planted fault, ignore harmless changes and differ from the axes already kept.
   - the sizes are not axes. The draws share their real table's sizes, and the schema check compares them.
   - the grouping and y's relation to the groups get axes of their own with the grouped checks.
   - a table that cannot show an axis (e.g. a count column's statistic) leaves it missing.
   - the condition index is also missing if the sizes alone fix it (#125, 2027-01-02). It would always be 1 for a single covariate, and always infinite for no more rows than design columns.
   - an axis stays even if the generator cannot reach the real tables on it. It is then a named gap.
   - the statistics of missing values wait until the generator draws missing values.
3. y is measured like every other column, on axes of its own (2026-12-28):
   - it gets statistics of a column of its type, its largest relation with a covariate and, in the grouped checks, its between-group share per factor.
   - ranks, nearest neighbors and linear algebra may measure a table, but a tuned or trained model may not.

### The two checks

1. A table's schema is its sizes (rows, design columns, factors, groups per factor, nested or crossed), each column's type and its number of levels, y's included.
2. The schema check compares the real tables' schemas with the hyperprior's fields (2026-11-23):
   - the sizes are drawn coverage-first (ADR 0004), so the check asks only whether each real table's sizes can be drawn.
   - the type mix and the levels are compared with those of 1,000 drawn tables, by their distance per axis (ADR 0008).
3. The content check draws 99 datasets per real table, each at that table's schema (2026-12-28):
   - an override of `Scm` states each column's type and its levels.
   - on every axis, the real table is ranked among its draws (see Talts et al., 2020), if at least 20 of them show the axis.
   - a table beyond the default sizes is paired too, since its sizes are stated.
   - a real table's y is the response of its first documented model, if it has one.

### The gates

1. Two measures use the fractional rank (from 0 to 1) of each real table among its draws, on each axis separately (2026-12-29):
   - `bias`: the mean rank of the real tables. We subtract it from 0.5, so 0 reads as unbiased.
   - `dispersion`: the coverage error of these ranks (i.e. how often the empirical x % interval of the draws contains the real table, minus the nominal x %, averaged over x from 50 to 99).
   - We also report the probability integral transform (PIT) distance of the ranks. It says how far an axis is off, but not in which direction.
2. Two measures use the distance of a table to its 3 nearest tables, averaged over all axes (2026-12-31):
   - `diversity`: the share of draws that lie at least as close to their nearest _other draws_ as the real table does. We subtract it from 0.5, so 0 reads as equally spread out.
   - `fidelity`: the share of draws that lie at least as close to their nearest _real tables_ as their own real table does (cf. Naeem et al., 2020). We subtract 0.5, so 0 reads as equally close.
   - We average both shares over the real tables.
   - To get the distance between two tables, we rank them on each axis (among the real tables) and average their absolute rank differences over all axes. If only one of the two tables has an axis, we count a difference of 1 (and of 0 if neither has it).
   - We call the distance of a table to its nearest real tables its reach.
   - Real tables of the same source (e.g. the same R package) are exempt from these comparisons, as they resemble each other more than tables from other sources.
   - `diversity` leaves out the axes that fail `bias`, as a shift lowers it too. To compare two presets, we therefore measure `diversity` for both on the axes on which neither fails `bias`. We report the difference with its interval, but without a verdict.
3. A measure of 0 means that the draws are as good as the real table itself, and we tolerate an error of 0.10 (2027-01-02):

   | measure | fails | the draws are then | an error of 0.10 is about |
   |---|---|---|---|
   | `bias` | below -0.10 or above 0.10 | too low (if below) or too high (if above) | a shift of 0.36 SD on a normal axis |
   | `dispersion` | below -0.10 | too narrow | draws 0.8 times as wide as the real tables |
   | `diversity` | below -0.10 | crowded | draws 0.9 times as wide (#114) |
   | `fidelity` | below -0.10 | far from the real ones | draws 1.25 times as wide (#115) |

   - A perfect generator scores about 0 on every measure, as a real table and its draws are then exchangeable.
   - A high `dispersion` never fails, as a generator may be wider than the real tables on purpose. But if it is far too wide, its draws no longer resemble the real tables, which `fidelity` has to detect.
   - A high `fidelity` never fails either, but we never maximize it. Draws that are too narrow or crowded can raise it, which `dispersion` and `diversity` have to detect.
4. We bootstrap over the sources of the real tables to quantify the uncertainty of each measure (2026-12-31):
   - A measure only fails if its whole 95 % bootstrap interval lies beyond the limit.
   - It passes if the whole interval lies within the limit, and is undetermined otherwise. We report an undetermined measure, but never count it as a pass.
   - An axis that fewer than 30 real tables have is always undetermined. In 12 runs of the defaults against their own draws, `bias` failed 66 times, always on such an axis (#112).
5. We read the measures in the order of `bias`, `dispersion`, `diversity` and `fidelity`, so we don't mistake an earlier fault for a later one (2026-12-29):
   - If an axis fails `bias`, we don't read its `dispersion`, as a large shift also looks too narrow. If `bias` is undetermined, a shift may still read as too narrow.
   - A `fidelity` near 0 is only good news if no axis fails `dispersion` and `diversity` passes, as some faults hide each other (e.g. draws that are too narrow and combine the axes wrongly, or draws that are crowded and then widened).
   - We also report `bias` and `dispersion` for small and large tables apart, as opposite errors cancel in `bias`.
   - We also report the share of draws that have each axis, as the ranks cannot show an axis that the draws lack.
6. A failure has a fixed consequence (2026-12-31):
   - an axis that fails is a named gap with its cause, which the test lists by name. The schema check has named gaps too.
   - the list is built once, from the first run on the chosen axes, and may only shrink. A named gap leaves it once the axis passes.
   - if `diversity` or `fidelity` does not pass, the work stops until the cause is known. The measure is then a named gap too.
   - no axis, tolerance or seed changes in response to a score. A default may change to close a named gap, with an issue first.
7. The two-sample test (C2ST) and the distances are reported, beside the same statistics between two halves of the real tables. `fidelity` is also reported at 5 and 10 neighbors, to show whether a verdict depends on the choice of 3 (2026-12-29).
8. The real tables are split by their source into a part the hyperprior is fitted on and a part it is evaluated on. The split has a fixed seed.
9. A gate, a seed, the split and the list of named gaps change like a default, with an issue first.

### The validation of the measures (2026-12-28)

1. The measures are validated on the real tables of the fitting part, without the generator:
   - the tables are split by source. One half serves as the real tables and the other half as the draws, so the untouched case is perfect up to sampling noise.
   - faults are planted in the half that serves as the draws, at growing doses.
   - the faults, the doses and the pass rules are fixed before the run.
2. A measure has to react to its own faults and stay quiet on the others:
   - `bias` reacts to draws that are off-center or lack a structure (e.g. shuffled covariates).
   - `dispersion` reacts to draws that are too narrow.
   - `diversity` reacts to draws that are crowded, even if they are then widened.
   - `fidelity` reacts to draws that are too wide, combine the axes wrongly or lack axes.
   - if the real tables are resampled from the population that serves as the draws, neither `bias` nor `dispersion` may raise a false alarm in more than 5 % of the runs.
3. Crowding is planted among the real tables that show the same axes (419 tables on 16 axes). Among all tables it would mostly remove kinds of tables (e.g. those with count columns), which draws at their real table's schema never lack.
4. The generator enters one backup check, in which one of its draws takes the place of the real table at each schema:
   - it has to pass, and draws under `dependence='none'` have to fail `bias` on at least one relation axis.
   - it checks the pairing and the code. It does not show that the generator is realistic, since every generator passes against itself.
5. The grouped checks add group labels assigned at random as a planted fault.
6. No preset is scored before every measure passes. If a measure misses its fault, the work stops.
7. Every measure passed all of its rules (#111, `experiments/realism/measures.ipynb`).

### The order

1. The flat preset is evaluated first, on a sample of real flat tables, and the grouped preset after it on the registry (MixedBench's list of real grouped tables and their documented models).
2. A later kind of table (survival, item response) brings its own set of real tables and runs the same two checks.
3. TabICL v2's prior runs through the flat checks as a reported reference, from `experiments/`.
   It drops its constant columns, so we refuse each draw that lost one and no longer has the real table's schema (#125, 2027-01-02).

## Considered options

| question | chosen | rejected |
|---|---|---|
| the claim | `bias`, `dispersion`, `diversity` and `fidelity` | `bias` and `dispersion` alone, a C2ST gate, a bar from the first run |
| the measuring code | TabDGP's own, for both samples | MixedBench's measurer, a copy of it |
| the unit | one vector per dataset | rows per column beside it |
| y's statistics | a column's | a linear R², a refit by lme4 |
| the pairing | the schema | the sizes alone |
| the size defaults | read off the fields | read off drawn tables |
| the ranks | `bias` and `dispersion` of paired ranks | a pooled band, a count of the tables outside, the PIT distance alone, the Wasserstein-1 distance of the values |
| a model's y | outside the realism checks | a check of its own |
| `fidelity` | the reach, compared within a pair | a real table among the neighbors, improved precision, density, α-precision, one threshold |
| the reach's distance | percentiles among the real tables, every axis alike, 3 neighbors | pooled ranks, a weight per block, a robust scale, Mahalanobis, 2, 5 or 10 neighbors |
| the tolerance of `fidelity` | 0.10 | 0.25, the noise below 0 |
| crowded draws | `diversity` | `dispersion` alone, a gate at the top of `fidelity`, the distance to every draw |
| the choice of axes | checks on real tables alone, fixed before the run | an axis per issue, the simulator's faults |
| the validation | real tables alone | the generator's draws as real tables, simulated ranks |
| the names | `bias`, `dispersion`, `diversity` and `fidelity`, each 0 if perfect | recall and precision, location and scale, 0.5 if perfect |

1. **The claim:**
   - `bias` and `dispersion` alone are loose on a column's shape, since a wide mix of marginals contains every real table there.
   - `bias`, `dispersion` and `fidelity` together miss draws that are crowded and then widened (option 12).
   - A classifier separates every prior from real tables. Three searches over TabICL's prior kept its area under the curve above 0.95 (see Mind the Gap?, arXiv 2605.06343).
   - A prior rebalanced toward the feature correlations of real tables lost accuracy downstream (see Mitra-v2, arXiv 2609.04540, appendix C). `fidelity` therefore gets a lower limit and no target.
   - A bar set from the first run only shows that nothing got worse.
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
7. **The ranks:**
   - A pooled band (see ADR 0008) shows only a generator that is too narrow.
   - Paired ranks show both: too narrow piles the ranks at the ends, and too wide piles them in the middle.
   - A count of the real tables outside the range of their draws reads only the extreme ranks. With 347 tables on a normal axis, it caught a shift of half a standard deviation in 6 % of simulated runs, against 100 % for `bias`.
   - A count also asks whether an error is significant and not how large it is. An axis that few tables show then passes by default.
   - The PIT distance has no sign, and it barely sees draws that are slightly too narrow.
   - The Wasserstein-1 distance (W1) compares two samples, but each schema has only one real table.
   - More draws sharpen little, since the noise comes from the number of real tables. With 99 draws the coverage error of a perfect generator is close to 0 (-0.005 against -0.018 with 39).
   - At a tolerance of 0.05 the real tables could judge few axes, and one of 0.15 lets a shift of half a standard deviation pass.
   - The scale-draw experiment ranked each registry fit among 39 refits in the same way (#77).
8. **A model's y:**
   - A model's priors are coverage-first (ADR 0006), and the scale-draw experiment already compared them with the registry's fits (#77) and tuned three of their defaults on these (#79).
9. **`fidelity`:**
   - The share of generated tables with a real table among their nearest neighbors rises when the generator is too wide. In many dimensions the real tables lie in the middle of the generated ones (see Khayatkhoei and AbdAlmageed, 2023).
   - Improved precision has no known value for a perfect generator, and its value changes with the number of axes (see Naeem et al., 2020). Its limit could only be read off a run.
   - Density has an expected value of 1, but it is unbounded and noisy at a few hundred tables (see Naeem et al., 2020).
   - α-precision needs an embedding that is trained on the real tables (see Alaa et al., 2022).
   - One threshold for all tables is set by the oddest real tables, so a wide generator passes it at a common schema (see Mind the Gap?, arXiv 2605.06343).
   - The few hundred real tables lie far apart. That lengthens a real table's reach as much as its draws', so their comparison is unaffected.
   - Tables from one source resemble each other, and a generated table has no such sibling. A table's own source is therefore left out.
   - The perfect value of 0 holds for any distance and any number of neighbors, so both were chosen on the measured tables (option 10).
10. **The reach's distance:**
    - The candidates were compared on simulated tables with a known fault (#97), and then on real tables with the faults to which `fidelity` has to react: draws that are too wide, combine the axes wrongly or lack axes (#111). The rules were fixed before each run, and the score of the defaults was not among them.
    - Ranks pooled over real and generated tables (ADR 0008) take their scale from the generator, which supplies nearly all of the tables. A real table's code moved by 0.12 on average between two generators, so they were not measured on one scale (#97).
    - Percentiles among the real tables from other sources are the same for every generator.
    - A weight per block of axes scored like the equal weight per axis and needs a list of blocks.
    - A robust scale per axis with a Euclidean distance is the design of Structural Coverage (arXiv 2609.06912). One heavy-tailed axis then decides the distance. It hardly reacted to wrong combinations: `fidelity` fell by 2.9 standard deviations over the splits, against 7.3 for the percentiles.
    - A Mahalanobis distance needs a covariance, but most tables lack whole blocks, so it exists only pairwise and is indefinite. It was not sharper, and the score of the defaults moved from -0.14 to 0.07 with the shrinkage and the cost of a missing axis (#97).
    - 5 neighbors are the choice of Naeem et al. (2020) and of Mind the Gap?, but 3 reacted more to all three faults.
    - 10 neighbors reacted more than 3 to draws that are too wide, but less to the other two faults.
    - Fewer neighbors make `fidelity` less reliable between two halves of the sources. 3 neighbors gained enough on 5 to make up for it, but 2 gained little on 3 (in a prototype).
    - The mean of the neighbors' distances reacted at least as much as their median or their largest (#97).
11. **The tolerance of `fidelity`:**
    - The defaults are to be matched to real tables and then widened, so they will be wider than the real tables on purpose. A tolerance at the noise below 0 would reject them.
    - On the real tables of the fitting part, draws twice as wide scored -0.11 (#111). In a prototype, draws three times as wide scored -0.16 and draws of which half were junk -0.17. That twice as wide is the most we accept is a judgment.
    - These draws were shared by all real tables. On draws paired by schema, the same faults score lower (#115): draws twice as wide -0.31, 1.5 times as wide -0.20 and 1.25 times as wide -0.12. The limit is therefore stricter than this judgment.
    - Draws 20 times as wide still scored -0.25 in the prototype, so a tolerance of 0.25 would reject almost nothing.
    - The defaults of the flat preset fail it, which is a named gap (#112). The tolerance does not move in response to a score.
12. **Crowded draws:**
    - A generator crowds its draws if it keeps drawing nearly the same tables at a schema. The draws are then too narrow, but widening them hides it from `dispersion`.
    - With half of the draws kept and then widened 1.25 times, `dispersion` read 0.06 and `fidelity` -0.03, so both looked fine. `diversity` read -0.20 (#111).
    - `fidelity` rises if the draws are crowded and falls if they are widened. A gate at its top, on the mean or on a count of the tables, therefore misses draws with both faults.
    - The mean distance to every draw, instead of the nearest ones, grows with the widening and hardly saw these draws in a prototype.
13. **The choice of axes:**
    - Axes added issue by issue are never checked against each other. 38 of the 83 axes that grew this way could not fail on the fitting part's tables (#109).
    - The defaults are later fitted to the axes. Axes chosen by the simulator's faults would let the generator help choose how it is judged.
14. **The validation:**
    - The defaults miss the real tables in ways we do not know yet, so a check on them cannot show whether a measure or the defaults are at fault.
    - Draws of the generator in the place of the real tables have a known truth, but they lack what is odd about real tables (e.g. ties, sources that resemble each other). Measures validated on them would also depend on the generator they judge.
    - Simulated ranks skip the measured tables altogether.
15. **The names:**
    - Bias and dispersion are how the histogram of such ranks is read (see Talts et al., 2020).
    - Fidelity and diversity are the established pair for generative models (see Naeem et al., 2020).
    - Beside a `dispersion`, precision reads as an inverse variance. It is also not the precision of Kynkäänniemi et al. (2019).
    - With 0.5 as a perfect value for two of the measures, a reader has four limits to remember. With 0, the sign says in which direction the draws are off.

## Consequences

- **Blind spot:** no axis reads how well the covariates predict y together, so it is not a named gap.
- **The population:** the axes depend on the real tables they were chosen on. The same checks on 45 tables of TabArena kept 25 axes, 14 of them among the 44. Of the other 30, 26 were shown by too few of its tables to be tested. TabArena also kept 11 axes that the flat sample dropped, most of them shares of outliers, zeros or values at a bound (#109).
- **Not monotone:** `not_monotone_p90` breaks ties by the order of the rows, so shuffling them moves it in 6 % of the flat sample's tables and in 18 % of TabArena's.
- **Combinations of the axes:** `bias` and `dispersion` read each axis alone. `fidelity` falls if the axes are shuffled across tables, but it hardly sees axes that are tied too tightly. The defaults' draws, sorted on every axis so that they rise and fall together, scored 0.00 (#102).
- **Missing relations:** `fidelity` hardly sees draws without relations between their covariates. `bias` does.
- **Mild crowding:** on shared draws `diversity` misses most of it. With 75 % of the draws kept it reads -0.10, which is its limit, and -0.06 if they are then widened (#111). On paired draws it reads -0.14 (#115).
- **Number of axes:** the same fault moves `diversity` and `fidelity` farther on more axes, but their tolerance stays the same. Paired draws 0.8 times as wide read a `diversity` of -0.10 on 8 axes and -0.18 on 44 (#115). The share of the two distances, R / (R + D), depends on it less than the rank, but it failed three of the five rules that we had set for replacing the rank (#115).
- **Cut tails:** `diversity` does not see draws that lack the tails and are stretched back to full width, since no draw is then nearer to the others. It read 0.03 on simulated normal axes.
- **Undetermined axes:** many axes stay undetermined even for a perfect generator, mostly those of count, categorical and ordered columns, which few sources show. On average, 25 of 42 axes passed `bias` and 29 passed `dispersion` (#111).
- **The stated columns:** the override is public, since a study with a fixed design (e.g. a power analysis) states its columns too (#91).
- **`realism`:** gains the paired ranks with their `bias` and `dispersion`, plus `diversity` and `fidelity`. Its `c2st` and `distances` stay for two unpaired samples.
- **A reference for the grouped checks:** no public prior draws grouped tables. PluRel (arXiv 2602.04029) draws relational databases, whose child table joined to its parent is a grouped table.
- **Realism:** always means realism on the chosen axes (ADR 0008), and a downstream ablation remains the final test.
- **The schema check's bars:** both are guesses (#89). A size limit fails if more than 2 % of the real tables lie beyond it, and an axis of the type mix or the levels fails if its distance exceeds 0.1.
