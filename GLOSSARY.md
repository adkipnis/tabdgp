# TabDGP

A data-generating process for grouped and flat tables: what is drawn, under what structure,
and from which distributions. TabDGP draws covariates from a Cauchy-SCM; the outcome is either
another node in the SCM, or it is model-based (e.g. drawn according to a GLM/GLMM formula).

## Language

### Covariates

**Covariate generator**:
The process that draws a dataset's grouping structure and its typed covariate columns:
continuous, binary, categorical, ordered. Each covariate varies within groups or is on
the group-level.
_Avoid_: predictor simulation, feature matrix, X generator, design-matrix generator

**Design matrix**:
The numerical coding of the covariates that a linear predictor would see:
an intercept column, z-scored continuous columns, 0/1 binary columns, k − 1 treatment-coded
columns per categorical or ordered column.
The design is strictly derived from covariates.
Its rank d counts the intercept, so d = 1 is an intercept-only model.
The design-column budget of the SCM's hyperprior counts its columns besides the intercept, d − 1.
_Avoid_: X for the uncoded covariates, features

**Within-group covariate** / **group-level covariate**:
A covariate that varies within the groups of a factor, versus a constant within each group
of some factor (e.g. a school's size, a person's sex). A within-group covariate whose mean differs
between groups is called **group-confounded**.
_Avoid_: level-1 and level-2 variable, cluster-level, contextual variable

**Group share**:
How much of the variance of a within-group node is due to the group. This is one value per
node, at one grouping factor, and measures the extent of group confounding.
The between-group share can be larger, since the part of the node drawn per row may read
group-confounded parents.
_Avoid_: ICC unqualified (the fitter's, on the outcome), between-group share (what the
measurement pass records), random-intercept variance

**Quirk**:
A property of real tables that an independent and identically distributed (i.i.d.) simulator
lacks (e.g. group confounding, empty cells, rare levels, ties, bounds, irregular time, near dependence, leverage points).
_Avoid_: edge case, noise, messiness

### The graph

**Node**:
One variable of a dataset's structural causal model (SCM): a grouping factor, a group-level or
within-group covariate, a latent node or the outcome node (time and treatment later).
A node has a parent set and a mechanism.
A node without parents is called a root.
_Avoid_: feature, variable unqualified, neuron (of an MLP)

**Grouping factor**:
A root node or a table's categorical column, whose values assign every row to one of its m groups.
In a mixed model, the groups broadcast the random effects.
A dataset has none (a flat table) or at least one (a grouped table).
Two grouping factors are **crossed** when their groups combine freely, and **nested** when each
group of one lies within a single group of the other.
_Avoid_: factor alone (a categorical column), cluster, subject (one kind of grouping factor),
random-effects term

**Superior** / **subordinate**:
If the groups of factor A lie within the groups of factor B, B is superior and A is subordinate.
The row is subordinate to every factor.
The **immediate superior** of a factor is its superior with the most groups; its metadata
names it.
In a table, nesting is read from the codes, in whatever order the factors are named.
_Avoid_: coarser and finer, parent and child (the graph's edges), higher and lower level

**Unit**:
What a node is drawn once for: each row, or each group of one grouping factor.
A node drawn per group repeats its value across the group's rows (broadcast).
A covariate drawn per row is within-group, and one drawn per group is group-level.
The unit of a nested factor is subordinate to the unit of its superior.
The units of crossed factors have no order.
_Avoid_: level (a factor level, or the multilevel literature's level 1 and 2), hierarchy
level, grain, scope

**Mechanism**:
The function that computes a node's values from its parents' values and its own noise.
Each node draws one from a mechanism family: linear or a small multilayer perceptron (MLP).
A root's mechanism is just its noise.
_Avoid_: layer, activation (one part of it), edge function

**Generating graph**:
The directed acyclic graph of a dataset's nodes and their parents.
It also holds each node's unit and drawn mechanism settings (e.g. family, activation, scales).
The mechanisms' weights are drawn with the node values and not kept.
It is returned with every dataset.
_Avoid_: causal graph unqualified, DAG (one property of it), architecture

**Dependence**:
Whether the SCM draws edges among the covariates and the latent nodes, one choice per dataset.
Under `scm`, the default, the generating graph draws every edge.
Under `none`, every covariate and latent node is a root, so each column is its marginal alone,
and only the outcome node has parents.
A within-group covariate keeps its group part under both.
_Avoid_: correlation (one measure of it), copula (the SCM is one), structure, marginals preset

**Latent node**:
A node of the generating graph that is not a column of the table.
Its values are still returned, so the dataset stays white-box.
_Avoid_: hidden unit, confounder (a role a latent node can play)

**Column**:
A variable in the table: an observed node, a column written by a model, or a column of a given
table.
Its metadata holds its type (continuous, binary, categorical, ordered, count), its levels and
its role (grouping factor, covariate or outcome; time and treatment later).
A nested grouping factor also names its immediate superior.
A drawn column also records its marginal and the parameters its values were drawn with.
A table's metadata is either declared or inferred from the dtypes, and is checked against the
values in both cases.
_Avoid_: feature, variable unqualified

**Count**:
A column type for non-negative integers (e.g. a Poisson outcome).
A table's integer column is viewed as continuous by default, so a count covariate needs to be
declared.
The SCM's hyperprior draws no count covariates yet.
In the design matrix, a count is treated as a continuous column.
_Avoid_: integer column, discrete column (an ordered one)

**Factor level**:
One of the k categories of a binary, categorical or ordered column, or one group of a grouping
factor (R's `levels()`).
_Avoid_: level unqualified, category, class

**Marginal**:
The distribution that a continuous or count column's values are mapped onto after the SCM,
keeping their ranks.
A continuous column draws a family from a catalog (e.g. skewed, heavy-tailed, bounded,
zero-inflated).
A count column uses the Poisson.
_Avoid_: noise distribution (the root's), prior

**Post-hoc type**:
A binary, categorical or ordered type that a continuous node is turned into after the SCM, by
thresholds or bins on its values.
_Avoid_: dtype, encoding (the design matrix's)

### The draw

**Draw**:
The public call that returns one dataset, `draw_dataset`.
It is a pure function of a key and the SCM's hyperprior.
Many datasets are drawn by looping over indices.
_Avoid_: sample (a row or a value), generate, batch

**Key**:
A seed and an index, which identify one dataset.
The same key, hyperprior and versions of TabDGP and numpy give the same dataset bit for bit, in
any batch, worker or shard on one CPU type and numpy build.
_Avoid_: rng, random state, seed alone

**Dataset**:
What a draw returns: its covariates, the outcome, the generating graph, the values of the
latent nodes, the resolved hyperparameters, and the key with the package versions.
Its columns, named arrays in their natural dtype, are the covariates' and the outcome's.
The outcome is y's column under `scm`, and none under `none`.
The hyperparameters leave unresolved the fields that each column, node or grouping factor draws
for itself.
A dataset is never padded and never written to a file.
_Avoid_: batch, table (the columns alone), sample, corpus (the consumer's set of keys)

**Hyperprior**:
A config of distributions, one per field, from which a draw resolves its points.
The SCM's, `Scm`, draws every quantity of a dataset (e.g. sizes, graph, mechanisms, marginals,
types, quirks), and it is reached through a preset.
A GLM's or GLMM's, `Glm` or `Glmm`, draws the prior over its parameters.
A draw resolves `Scm` once per dataset, then draws one SCM from it: the generating graph and its
mechanisms.
In prose, an SCM, a GLM or a GLMM is a drawn model, and `Scm`, `Glm` or `Glmm` its hyperprior.
_Avoid_: prior (the fitter's, over parameters), config unqualified, meta-distribution

**Preset**:
A named SCM hyperprior for one kind of table, `Scm.grouped()` or `Scm.flat()` today, item
response, survival or causal later.
A preset only sets defaults and never adds a mechanism.
Every draw starts from one.
A preset names a kind of table; the dependence is an override on any preset.
The defaults of the grouped preset are to be matched to real grouped tables and then widened.
The realism checks evaluate a preset's defaults against real tables of its kind.
_Avoid_: dataset type, kind, mode

**Override**:
A point value or a distribution passed for one field of a hyperprior, which replaces its
default for that call.
Overrides choose the outcome's source or the dependence, or adapt a preset of `Scm` to a
study, an ablation or a size outside its range.
The stated columns are an override that sets each column's type and number of levels (y's
included).
_Avoid_: setting, parameter, hyperparameter

**Quirk axis**:
A field of the SCM's hyperprior that controls one quirk.
It is added only when measurements on real tables show the quirk strongly enough.
_Avoid_: noise, perturbation, augmentation

**Outcome node**:
The node `y` with role `outcome`.
It is drawn by default, at the row unit, as the last node of the generating graph and without
children.
Its parents are drawn like any node's, and its source says how y follows from them.
Under the dependence `none`, it is the only node with parents.
A dataset has at most one.
_Avoid_: target, label, response unqualified, dependent variable

**Outcome source**:
Where a dataset's own y comes from, one per dataset.
Under `scm`, the default, y is a node like the others, with a marginal or a post-hoc type.
Under `none`, the dataset has no y.
A model draws a y of its own on a dataset's covariates.
_Avoid_: form, mode, kind, outcome type (its column type), outcome model (a model's)

**Likelihood**:
The distribution y is drawn from, given a function of the parameters and the covariates (the
linear predictor in a GLM).
Its response family and that family's shape define it.
A fitter states a likelihood of its own, which may differ.
_Avoid_: observation model, noise model, sampling distribution

**Response family**:
The likelihood's family, with its canonical link.
A model states it, and it is never drawn.
It is Gaussian, Bernoulli, Poisson, Student-t, negative binomial, latent-noise Bernoulli, Gamma
or beta, the last five with a shape of their own.
A model may state the shape, else each dataset draws it from the family's default.
The shape is a point, which a fitter of that family states as known.
Student-t, negative binomial and latent-noise Bernoulli make a dataset misspecified for a fitter
of their base family (Gaussian, Poisson, Bernoulli).
_Avoid_: distribution unqualified, marginal (a covariate's)

**Covariates**:
What a model reads: the observed columns (the grouping factors and the covariates), their
metadata, how the rows are grouped, and the score.
A dataset's covariates come from its SCM.
A table's covariates are read from the table and have no score.
_Avoid_: X (the design matrix), features, inputs

**Model**:
A function of the covariates and a generator, which draws an outcome on them.
It returns the columns it writes, their metadata and its ground truth.
TabDGP's own are the generalized linear model (GLM) and the generalized linear mixed model
(GLMM) on the design matrix.
Both state a response family and have fixed effects, the GLMM adds random effects per grouping
factor, and both can add a deviation.
A study can pass its own (e.g. a Gaussian process, an MLP).
A model's outcome is keyed like a dataset, on a stream of its own.
_Avoid_: likelihood (one part of it), head, outcome function, target function

**Score**:
The outcome node's value in the SCM, z-scored: its mechanism over its parents (latent ones
included) plus its noise.
Under `scm`, it is rank-matched onto y's marginal or post-hoc type, and the covariates carry it.
A GLM or GLMM adds it to the linear predictor as the deviation.
A study's model may ignore it.
A dataset drawn under `none` and a real table have no score.
_Avoid_: latent outcome, y*, η (the linear predictor), f

**Deviation**:
The score, scaled and added to the linear predictor of a GLM or GLMM.
Its scale is zero by default.
It makes the dataset misspecified for every GLMM, while the fixed and random effects stay the
exact ground truth.
If the outcome node has a latent group-level parent, the deviation is endogenous.
A nonzero deviation on covariates without a score fails.
_Avoid_: perturbation, nonlinearity, misspecification (the fitter's view of it), noise

**Prior**:
The prior of a GLM's or GLMM's parameters, resolved per dataset and stored with it: what a
well-specified fitter would state.
A fitter may state another.
It holds the family of the fixed effects, the location and scale of the intercept and of each
slope, the family of the random-effect standard deviations, shared by the grouping factors, and
the scale of each, the family and scale of the residual, and the shape of each correlation prior.
By default, the slopes have a scale each in about half the datasets and share one in the rest, and so do each factor's random effects.
A slope's location is zero for most slopes and a hypothesis for the rest.
It also holds the linear predictor's standard deviation, the signal share and the split that set
the scales.
It draws the parameters on its own, so a ground truth can be resampled under a fixed prior.
_Avoid_: prior context, hyperparameters unqualified (the hyperprior's)

**Parameters**:
What a GLM or GLMM draws from its prior per dataset, and what a fitter estimates.
They are the fixed effects, the residual's standard deviation and, per grouping factor, the random effects with their standard deviations and correlation.
They are drawn on the standardized scale.
_Avoid_: hyperparameters (the prior's and the hyperprior's), coefficients (the fixed effects alone)

**Random effect**:
A parameter α of the outcome per group of a grouping factor: an intercept or a slope.
A group's random effects are drawn jointly.
They are counted in design columns, so a slope on a categorical or ordered column takes k − 1.
Only the outcome node draws random effects.
A group-level node, latent or observed, is part of the covariates, which a GLMM takes as given.
_Avoid_: group effect, b (an earlier letter), random intercept for a latent group-level node

### The realism checks

**Realism**:
How closely simulated tables resemble real ones, on a chosen set of summary statistics (the axes).
It says nothing about properties that no axis describes.
Four measures quantify it: bias and dispersion per axis, diversity and fidelity over all axes.
A measure of 0 means that the simulated tables are as good as the real table itself.

**Summary vector**:
The statistics that describe one table (e.g. the median skewness of its continuous columns).
Each of these statistics is called an axis, and is measured alike on real and simulated tables.
A statistic of single columns is aggregated over the covariates (by the median, maximum or
minimum).
An axis is missing if the table cannot show it (e.g. the skewness of its counts, if it has none).
_Avoid_: features (the classifier's view of it), meta-features, embedding

**Schema**:
The sizes and the column types of a table, as opposed to its values.
The sizes are its rows, design columns, grouping factors (nested or crossed) and groups per factor.
Each column (also the outcome) has a type and, if it has levels, their number.
_Avoid_: structure, layout, metadata (a column's, which a dataset carries)

**Source**:
The collection that a real table was published in (e.g. an R package).
Tables of one source resemble each other, so the realism checks do not treat them as independent.

**Schema check**:
Tests whether the defaults of a preset draw realistic schemas.
For the sizes, it only asks whether those of each real table can be drawn.
For the covariates, it compares their types and numbers of levels with those of simulated tables.
_Avoid_: schema proof

**Content check**:
Tests whether the values of simulated tables are realistic, using all four measures.
The tables are simulated at the schema of each real table, so the check judges the columns and their
relations, and not the sizes or the column types.
_Avoid_: content proof

**Pairing**:
Comparing each real table with several tables that are simulated at its schema (its draws).
This way, a difference between a real table and its draws does not come from the schema.
Each of the four measures is averaged over the real tables.
_Avoid_: matching (the hyperprior's fit to the registry), conditioning

**Bias**:
Whether the draws are too low or too high on an axis.
Each real table gets a rank among its draws, i.e. the share of its draws that lie below it.
Bias is 0.5 minus the mean rank of the real tables.
It is negative if the draws are too low and positive if they are too high.

**Dispersion**:
Whether the draws are too narrow or too wide on an axis.
It is the coverage error of the same ranks, i.e. how often the central x% interval of the draws
contains the real table, minus x% (averaged over x from 50 to 99).
It is negative if the draws are too narrow and positive if they are too wide.
It is not read on an axis that fails bias, as a large shift also looks too narrow.
_Avoid_: a count's dispersion unqualified (its variance over its mean, an axis)

**Diversity**:
Whether the draws are crowded, i.e. closer to each other than the real table is to them.
It is 0.5 minus the share of draws that lie at least as close to their nearest other draws as the
real table does.
It is negative if the draws are crowded.
A shift lowers it too, so it leaves out the axes that fail bias.
It does not say how much of the variety among real tables the simulator covers.

**Fidelity**:
Whether the draws lie too far from the real tables.
It is the share of draws that lie at least as close to their nearest real tables as their own real
table does, minus 0.5.
It is negative if the draws lie too far away.
A high fidelity is not a goal, as draws that are too narrow or crowded can raise it.

**Reach**:
How far a table lies from the real tables, i.e. its mean distance to the nearest ones.
Fidelity compares the reach of the draws with that of their real table.
The distance of two tables (also used by diversity) is the absolute difference between their ranks
among the real tables, averaged over all axes.
An axis that only one of the two tables has counts as the largest possible difference.
Real tables of a table's own source are left out (a draw shares the source of its real table).
_Avoid_: radius, neighborhood

**Undetermined**:
The verdict on a measure that neither passes nor fails.
Every measure has a lower limit slightly below 0, and bias also has an upper one slightly above 0.
A measure passes if its whole interval (from a bootstrap over the sources) lies within its limits,
and fails if the whole interval lies beyond one of them.
An axis on which too few real tables can be ranked is always undetermined.
_Avoid_: inconclusive, not significant

**Two-sample test**:
A classifier two-sample test (C2ST), i.e. how well a classifier tells two samples of tables (e.g.
simulated and real ones) apart by their summary vectors.
The area under the curve (AUC) is about 0.5 if it cannot tell them apart, and 1 if it always can.
It is only reported, so no realism check passes or fails by it.
_Avoid_: discriminator, realism score

**Null**:
The values of a test's statistic (the AUC) that are expected if both samples have one distribution.
To get them, random sources swap their sample (with all of their tables) and the test is repeated.
If the actual statistic lies above nearly all of these values, the samples differ.
_Avoid_: baseline, chance level unqualified, significance

**Containment test**:
Tests whether one sample's summary vectors lie inside the band of another's, its 1st to 99th
percentile per axis.
It compares two unpaired samples, where no rank among paired draws exists.
_Avoid_: coverage (the fitter's credible-interval property), support (the band is its estimate)

**Planted fault**:
A known fault that is put into real tables or their summary vectors on purpose (e.g. shuffled
covariates), to test the axes and the measures before they judge the simulator.
A measure has to be sensitive to growing doses of its own faults, and stay invariant where it should
(e.g. bias has to detect a shift, but not that the draws are too wide).
_Avoid_: perturbation, corruption, negative control

**Named gap**:
A known failure of a preset's defaults in a realism check.
Its cause is listed if known (e.g. real tables store rounded numbers, simulated ones hardly do).
It concerns a single axis, diversity, fidelity or a part of the schema (e.g. the share of a type).
The tests fail on any failure that is not listed.
The list may only shrink, i.e. a gap leaves it once it passes.
_Avoid_: known failure, expected failure
