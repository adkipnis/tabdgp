---
status: accepted
date: 2026-10-24
---

# 0008 - Summary vectors compared on ranks

One module, `fidelity`, compares two samples of summary vectors (#58).
The fidelity checks (the tests that compare generated and real tables) use it, and so will the hyperprior's fit (matching the grouped preset's defaults to real grouped tables).
It draws nothing, and the caller turns each dataset into its summary vector.
Each axis (one summary statistic) is ranked over both samples.
The two-sample test compares the samples on every axis at once, and a Wasserstein-1 distance on each axis alone.
Each statistic is tested against a permutation null.
The two-sample test and the permutation null come from BayesVet.
The containment test returns the share of one sample inside the other's band.

## Decisions

1. A sample is a float array of shape (s, p), with s datasets and p summary statistics. A missing statistic is NaN.
2. The module reads nothing from the registry (MixedBench's list of real grouped tables and their documented models):
   - the caller reads the registry's files, so `src/` imports nothing downstream.
   - the pairing is the caller's, by an override.
3. Each axis is ranked over both samples:
   - tied values get their mean rank.
   - a rank r is scaled to (r − 1/2)/N, where N is the number of observed values.
   - a missing value gets −1, below every rank.
   - e.g. 2, 5, 5 and a missing value get 1/6, 2/3, 2/3 and −1.
4. The classifier two-sample test (C2ST, `c2st`) is BayesVet's `agreement.c2st` with its random forest, scikit-learn's defaults with leaves of at least 5 draws. Its statistic is the AUC (the area under the receiver operating characteristic curve), averaged over 5 stratified folds (2026-12-09):
   - the recipe follows `c2st` of sbi, the Python package for simulation-based inference (SBI), which scores the accuracy.
   - there is one recipe and no classifier argument.
   - the caller's generator seeds the forest and the folds.
   - chance stays at 0.5 for any sample sizes, so the generated sample can be as large as the caller wants.
   - the forest reads each axis's codes, a missing value at −1, since BayesVet refuses a missing value.
   - BayesVet is an optional dependency (`tabdgp[fidelity]`), which `fidelity` imports.
5. `distances` computes the Wasserstein-1 distance per axis between the two samples' ranks, which is the area between their empirical distribution functions.
6. Each statistic is tested against BayesVet's permutation null, `nulls.permutation_null` (2026-12-09):
   - the null shuffles the pooled rows between the two samples and reruns the test, 200 times by default.
   - the p-value counts the statistic as part of its null, (k + 1)/(B + 1) with k of the B permuted statistics at or above it, so it is never 0 (see Phipson and Smyth, 2010).
   - the module sets no bar (the threshold a check must pass); the caller does.
7. `containment` returns the share of one sample's rows inside the other sample's band, per axis and on every axis:
   - the band spans the 1st to 99th percentile by default.
   - its ends are observed values, so ranks and values agree on which rows are inside.
   - with the real tables as the reference, it is the share of generated rows inside the real band; otherwise the share of real rows inside the generated band.
   - it compares two unpaired samples. Paired draws are read by the real table's rank among them (ADR 0009).

## Considered options

| question | chosen | rejected |
|---|---|---|
| coding | ranks | z-scores |
| classifier | a random forest | k-NN, the SBI benchmark's MLP |
| classifier's statistic | the AUC | the balanced accuracy |
| global score | the C2ST | maximum mean discrepancy |
| distance per axis | Wasserstein-1 | Kolmogorov-Smirnov |
| null | permutations | a binomial around 0.5 |
| containment | a percentile band per axis | a support metric |

1. **Coding:**
   - A random forest grows the same trees under any monotone transformation, so ranks and z-scores (as in sbi) differ only in where the missing values go.
   - On z-scores, a heavy-tailed axis would dominate the distances.
2. **Classifier:**
   - k-NN (k nearest neighbors) needs a guessed k, and its only advantage was one dependency less.
   - The MLP (multilayer perceptron) of the SBI benchmark has two hidden layers of 10 p units. It needs scaling and many iterations to reach the forest's accuracy at these sizes.
3. **Classifier's statistic:**
   - The AUC reads the forest's scores, so a weak classifier lowers it less than the accuracy (see Bansal et al., 2026, arXiv 2507.17026).
   - The leaves of at least 5 draws are BayesVet's tuned setting, tuned on posterior draws and not on summary vectors.
4. **Global score:**
   - Maximum mean discrepancy with the median heuristic is sensitive to its bandwidth on multimodal samples (see sbibm, the SBI benchmark).
   - It adds nothing the C2ST does not already show.
5. **Distance per axis:**
   - Kolmogorov-Smirnov uses only the largest gap between the distribution functions, so it is noisier than Wasserstein-1, which integrates the whole gap.
6. **Null:**
   - A binomial null around 0.5 (see Lopez-Paz and Oquab, 2017) is wrong for cross-validated accuracies, because the folds are correlated.
   - A permutation null is exact for any classifier.
7. **Containment:**
   - A support metric (e.g. k-NN coverage, or precision, recall, density and coverage) needs a distance between summary vectors and a known value for a calibrated generator.
   - The fidelity checks' precision has both for paired draws (ADR 0009).

## Consequences

- **Recall first:** of the distributional measures, coverage tracked downstream performance, the accuracy on real tables of a consumer (a package that trains on the datasets) (see Structural Coverage, arXiv 2609.06912).
  - The fidelity checks gate on recall and on a floor of precision (ADR 0009).
  - A classifier separates every prior from real tables, and its accuracy did not predict performance (see Mind the Gap?, arXiv 2605.06343).
  - The C2ST shows how far apart the samples are, and the distances show on which axes.
  - A downstream ablation remains the final test: a consumer trained with and without a change, compared on real tables.
- **Consistency checks only:** the fidelity checks' summary vector and bar are documented as consistency checks, never claimed as realism in the README or a paper.
