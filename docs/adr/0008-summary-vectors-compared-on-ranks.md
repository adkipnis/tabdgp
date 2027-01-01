---
status: accepted
date: 2026-10-24
---

# 0008 - Summary vectors compared on ranks

One module, `realism`, compares two samples of summary vectors (#58).
The realism checks (the tests that compare generated and real tables) use it, and so will the hyperprior's fit (matching a preset's defaults to real tables of its kind).
It draws nothing, and the caller turns each dataset into its summary vector.
Each axis (one summary statistic) is ranked over both samples.
The two-sample test compares the samples on every axis at once, and a Wasserstein-1 distance on each axis alone.
The two-sample test never splits a source (the collection a real table was published in) and has a permutation null.
The distances have no null.
The containment test returns the share of one sample inside the other's band.

## Decisions

1. A sample is a float array of shape (s, p), with s datasets and p summary statistics. A missing statistic is NaN.
2. The module reads nothing from the registry (MixedBench's list of real grouped tables and their documented models):
   - the caller reads the registry's files, so `src/` imports nothing downstream.
   - the caller pairs each real table with its draws, by an override (ADR 0009).
3. Each axis is ranked over both samples:
   - tied values get their mean rank.
   - a rank r is scaled to (r − 1/2)/N, where N is the number of observed values.
   - a missing value gets −1, below every rank.
   - e.g. 2, 5, 5 and a missing value get 1/6, 2/3, 2/3 and −1.
4. The classifier two-sample test (C2ST, `c2st`) uses the random forest of BayesVet's `agreement.c2st`, scikit-learn's defaults with leaves of at least 5 draws. Its statistic is the AUC (the area under the receiver operating characteristic curve), averaged over 5 stratified folds (2026-12-31):
   - each fold holds whole sources, so the forest is never tested on a source it was trained on (#114).
   - the caller states the source of every table in both samples. A generated table drawn at a real table's schema has the source of that table.
   - the recipe follows `c2st` of sbi, the Python package for simulation-based inference (SBI), which scores the accuracy.
   - there is one recipe and no classifier argument.
   - the caller's generator seeds the forest and the folds.
   - the forest reads each axis's codes, a missing value at −1.
   - BayesVet and scikit-learn are optional dependencies (`tabdgp[realism]`), which `realism` imports.
5. `distances` computes the Wasserstein-1 distance per axis between the two samples' ranks, which is the area between their empirical distribution functions. It has no null, since no check reads its p-value (2026-12-31, #114).
6. The two-sample test has a permutation null (2026-12-31):
   - each source keeps or changes its side as a whole, with probability 1/2, and the test is rerun, 200 times by default.
   - both samples need about as many sources, since each side of the null gets about half of them. Each side holds at least 5, one per fold.
   - the p-value counts the statistic as part of its null, (k + 1)/(B + 1) with k of the B permuted statistics at or above it, so it is never 0 (see Phipson and Smyth, 2010).
   - the module sets no bar (the threshold a check must pass), and the realism checks only report the test (ADR 0009).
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
| null | permutations of whole sources | permutations of tables, a binomial around 0.5 |
| folds | whole sources | tables |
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
   - A permutation null fits any classifier, if it permutes what is exchangeable. The tables of one source resemble each other, so these are the sources and not the tables.
   - With permuted tables, all of 60 random halves of the real tables by source got a p-value below 0.05, although they hold no difference (#114).
7. **Folds:**
   - Folds over tables let the forest recognize the sources. Its AUC on two samples without a difference then depends on how they share sources: 0.67 on halves of the real tables, but 0.41 on two draws per real table (#114).
   - With folds over whole sources both score about 0.5. They cost some power, i.e. an AUC of about 0.86 instead of 0.92 on a planted difference.
   - BayesVet compares posterior draws, which have no sources, so these folds and their null are written here.
8. **Containment:**
   - A support metric (e.g. k-NN coverage, or precision, recall, density and coverage) needs a distance between summary vectors and a known value for a perfect generator.
   - The `fidelity` of the realism checks has both for paired draws (ADR 0009).

## Consequences

- **Coverage first:** of the distributional measures, coverage tracked downstream performance, the accuracy on real tables of a consumer (a package that trains on the datasets) (see Structural Coverage, arXiv 2609.06912).
  - The realism checks gate on the `bias`, the `dispersion`, the `diversity` and the `fidelity` of paired draws (ADR 0009).
  - A classifier separates every prior from real tables, and its accuracy did not predict performance (see Mind the Gap?, arXiv 2605.06343).
  - The C2ST shows how far apart the samples are, and the distances show on which axes.
  - A downstream ablation remains the final test: a consumer trained with and without a change, compared on real tables.
- **Realism:** always means realism on the chosen axes. The README and a paper claim no more than that.
