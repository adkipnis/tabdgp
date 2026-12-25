---
status: accepted
date: 2026-10-14
---

# 0004 - Presets and coverage-first sizes

A draw takes a preset of the SCM's hyperprior, which chooses the kind of table that gets sampled.
The flat preset draws no grouping factor.
The grouped preset keeps the defaults.
The fidelity checks (the tests that compare generated and real tables) certify each preset's defaults.
Sizes are drawn coverage-first, which means log-uniform or uniform over their range.
A count bounded by another field is truncated at that field's value.
A superior factor has fewer groups than its subordinate one.
The group sizes are equal or follow a symmetric Dirichlet.

## Decisions

1. `draw_dataset(seed, index, scm)` takes a preset of the SCM's hyperprior and has no default:
   - `Scm.grouped()` keeps the defaults and `Scm.flat()` sets `factors = 0`; the fidelity checks certify both presets.
   - a later kind of table (item response, survival, causal) is a preset that fixes fields, never a branch in `draw_dataset` nor a new mechanism.
   - an override serves a study, an ablation or a size outside a preset.
2. A count bounded by another field draws from its distribution truncated at that field's resolved value:
   - the table's length (`rows`) resolves first.
   - the design-column budget (`design_columns`) is truncated at `rows // 2`, so a table has at least two rows per design column.
   - a factor's number of groups (`groups`) is truncated at `rows`, or at one below its subordinate factor's.
3. Sizes are drawn coverage-first: a size is log-uniform, so every decade gets equal mass, and a count is uniform.
4. The number of grouping factors (`factors`) is `UniformInt(1, 3)`:
   - precedent: in MixedBench 1.0.1's registry (its list of real grouped tables and their documented models), the 90th percentile (p90) is 2 and the maximum 5.
5. The share of nested factors (`nested_share`, ADR 0003) is a guess of `Uniform(0.2, 0.6)`:
   - precedent: 134 two-factor tables are nested and 184 crossed.
6. The factors draw their `groups` bottom-up, `LogUniformInt(2, 400)` each (precedent: median 32, p90 361):
   - a factor's floor is the lowest value of `groups` (2 by default) plus its depth (the number of factors superior to it), so every superior factor still gets that lowest value.
   - e.g. a chain of 3 factors draws at least 4 groups at the bottom, 3 in the middle and 2 at the top, so it needs 3 values of `groups` and 4 rows; fewer fail at construction (`groups`) or at resolve (`rows`).
   - `groups` also takes a tuple, one point per factor in the factors' order, so the sizes can be paired to a real table's fit (#59).
7. The group sizes follow the symmetric Dirichlet the registry fitted per factor (RDB-PFN's urn, with Gamma(κ) weights per group, normalizes to it):
   - with the share `balanced_share` (1/3; precedent: 38.8 % of factors) the groups are equally large, the remainder one more for the first groups (10 rows into 3 groups: 4, 3 and 3).
   - otherwise each group gets one row, and the remaining n − m rows are multinomial over Dirichlet(`size_alpha`) proportions, with `size_alpha` drawn per factor from `LogUniform(0.5, 500)` (precedent: p5 0.97, median 50).
   - every group is non-empty, so no draw is retried.
8. The two shares of ADR 0003 are guesses: `group_level_share` is `Beta(2, 4)`, at the registry's 31 %, and `group_share` is `Beta(0.5, 2)`, with mass near zero.

## Considered options

| question | chosen | rejected |
|---|---|---|
| kind of table | a preset | a keyword argument of `draw_dataset` |
| default kind | `factors` from 1 | `factors` from 0 |
| bounded count | truncated | clipped after the draw |
| a superior factor's groups | fewer than the subordinate's | at most as many |

1. **Kind of table:**
   - A bool `flat` is not future-proof.
   - A `Literal` of kinds makes every kind a branch inside `draw_dataset`, which can contradict an override.
2. **Default kind:**
   - The defaults are what a consumer trains on and the fidelity checks certify, so grouped tables are the default and the flat table the other preset.
3. **Bounded count:**
   - A draw clipped afterwards piles mass on the bound: at n = 20, 57 % of the draws from `LogUniformInt(2, 400)` would become all-singleton tables.
4. **A superior factor's groups:**
   - Equal counts put one subordinate group in each superior group, the same partition relabeled, which gives two random effects no GLMM (generalized linear mixed model) tells apart.
   - At most as many groups forces equal counts when the subordinate factor has 2 groups, and equal counts hit 15.9 % of nested pairs under `grouped()`.
   - Turning such a pair crossed honors `nested_share` only sometimes.

## Consequences

- **No override by default:** a consumer (a package that trains on the datasets) calls `draw_dataset(seed, index, Scm.grouped())` and passes nothing.
- **The fidelity checks:** certify `flat()` first, on MixedBench's flat sample (mb#72), then `grouped()` on the registry (ADR 0009).
- **`size_alpha`'s floor:** the registry's smallest concentration, 0.025, lies below the floor of 0.5.
  - the fidelity checks decide whether to widen it.
