<!-- shared conventions: generated, do not edit by hand; propose a change in an issue -->
# Conventions

The rules a change is reviewed against: the shared ones first, this repository's own under the
last heading. The [ADRs](adr) give the reasons behind the larger ones.

## Tooling

- **uv:** for all Python; `uv run` everything from the repository root, without `cd`.
- **CI:** `ruff format` (100 columns, single quotes) and `pytest`, the slow tests included.
- **argparse:** blocks wrapped in `# fmt: off` / `# fmt: on`.
- **Dependencies:** an issue before adding a heavyweight one.
- **Language bar:** `.gitattributes` sets `*.ipynb linguist-detectable=false` where notebooks
  exist, since their outputs outweigh the code in GitHub's language bar.

## Design

After Ousterhout, *A Philosophy of Software Design*.

- **Deep modules:** a small interface over much functionality; an interface as complex as its
  implementation folds into its caller or callee.
- **Information hiding:** each module owns one design decision (a file format, a tensor layout,
  a prior's parameterization) no other module depends on. Split code by what it knows, not by
  when it runs.
- **One home per fact:** in code and docs, linked from everywhere else. A rule written twice (a
  truncation, an order, a loop's initial state) becomes one function, one named value or a call
  to the module that owns it.
- **Shared helpers:** a helper two modules need lives in `utils`.
- **No pass-throughs:** call the target directly, not through a method that forwards its
  arguments unchanged.
- **Pull complexity down:** the module absorbs the awkward case so callers stay simple; a fixed
  sensible behavior beats a new config parameter.
- **Define errors out of existence:** shape the interface so the invalid case cannot arise
  (accept the empty set, validate once at construction). The rest fails loudly: no fallbacks,
  defensive `try`/`except` or speculative generality.
- **Observed cases only:** branch only for a case seen on real inputs; add the next when use
  hits it.
- **Design it twice:** for a non-trivial interface, name two designs and why one wins before
  coding.
- **Obvious over clever:** the simplest form a reader guesses right on first read. If 200 lines
  could be 50, rewrite them.

## Changing code

- **Smallest change:** solves the problem and meets the design bar, no unrequested extras;
  adjacent code, comments and formatting stay untouched.
- **Scripts:** a `.py` or `.sh` script for a task that repeats or is error-prone by hand.
- **Borrowed code:** cites its source in the docstring; copied verbatim or imported and wrapped.
  A simplified rewrite gets a test that it matches the original up to numeric noise.

## Commits and issues

- **Pull requests:** the only way to `main`, squash-merged into one commit that names the change
  and closes its issue. The branch keeps the steps: failing test, code, fixes.
- **Issues:** every change to behavior or an interface starts as one. An issue holds only what a
  contributor needs, in a few lines: the problem, the decision, the check that closes it, the
  blocking issues.
- **Planning:** who works an issue, with which tool, model or budget, stays out of the tracker.
- **Closing a spec:** a spec of several tickets ends with two more: an automated simplification
  and code-review pass over the branch (the debloat), then a guided manual review, one file per
  session, with small refactors. Only then is the branch merged.
- **Deferred review:** a spec whose seams stay provisional until a later spec runs end to end
  merges after its last ticket, and the later spec's debloat and review cover both.
- **Releases:** a `vX.Y.Z` tag on `main` with release notes.

## Names

- **Spelling:** American (`standardized`, `behavior`, `catalog`) in names and prose; a released
  name spelled otherwise is renamed in the next release. Only a name an outside standard fixes
  (R's, a library's) keeps its spelling.
- **Project names:** lowercase in package, repository, paths and code (`metabeta`); capitalized
  in all prose (MetaBeta). A release keeps the package name (metabeta 0.6.0); a quote keeps its
  source's spelling.
- **Modules:** one lowercase word.
- **Case:** as in PEP 8, `PascalCase` for classes and `Literal` aliases, `snake_case` for
  functions, methods, variables, fields and `Literal` values (`'grouping_factor'`),
  `UPPER_SNAKE_CASE` for constants. A released name in camelCase is renamed in the next release.
- **Functions:** named for what they do, verb and object (`_resolve_column`), not what they
  return (`_column`). A test helper, read inside an assert, may name what it returns
  (`_density`).
- **Scopes:** one thing keeps one name at every scope: its methods share a verb and each names
  its scope (`resolve_dataset` for every field drawn once per dataset, `resolve_field` for one); a
  counted quantity keeps its noun.
- **Counts:** a config field that counts is a plural noun (`rows`, `latent_nodes`), no `n_`
  prefix.
- **Directories:** `dir`, not `folder`.
- **DataFrames:** `table` and `tables`, never `df` or `frame`.
- **Rows:** a row is one observation of a dataset, never one dataset of a batch.
- **Leading underscore:** a pipeline step, or anything no other module imports.

## Code

### Imports and types

- **Absolute imports:** `from <package>.<module> import name`, never relative.
- **Library names:** imported directly when unmistakable (`BaseModel`), renamed when they shadow
  the standard library (`dataclass as pydantic_dataclass`); a module aliased only by its
  community's convention (`np`, `pd`).
- **Whole modules:** a module that names nothing by its caller (`likelihood.draw`) is imported
  whole, `from <package> import <module>`, so each call says whose it is.
- **Packages:** `__init__.py` holds no code and at most a one-line docstring: it imports the
  public names from their modules and lists them in `__all__`.
- **Modern typing:** `X | Y`, built-in generics, `from __future__ import annotations`.
- **Fixed options:** `Literal[...]`, a type alias once it repeats.
- **Config models:** Pydantic, rejecting unknown fields (`extra='forbid'`).
  A check a type can state is a constraint (`PositiveFloat`, `Field(ge=3)`);
  `__post_init__` or a model validator holds only the checks across fields.
- **Checks across fields:** one model validator per rule, named for what it checks
  (`_check_groups_fit`). Its error starts with the field at fault and names the limit.

### Control flow

- **Statements:** one per line; f-strings.
- **Readable over compact:** unless runtime efficiency pays, one operation per line, each long
  expression or meaningful intermediate named on the line before, a loop where a comprehension
  would nest.
- **Method order:** steps in the order you would describe them; a step with its own `if` ladder
  or loop becomes a method.
- **Searches:** a plain loop with an explicit check after it, not `for`/`else`, `while True` or
  `next()` on a generator.
- **One loop:** fills its result as it goes; a second loop that only repackages the first one's
  output folds into it.
- **Growing lists:** several items join a list in one `+=` of a list literal, not an `append`
  each.
- **Pairs:** unpacked into names (`low, high = ends`, `fewest_rows, _ = rows`), not read by
  `[0]` and `[1]`.
- **Conditional expressions:** `a if c else b` only on a short line.
- **Lookup tables:** literal dicts or `if` chains, not built by comprehension, `dict.fromkeys`
  or `|`.
- **Dispatch:** cases that read different arguments are a `match` over their `Literal`, not a
  dict of wrappers with one signature.
- **Conditions:** tested once: one `if`/`else` sets every value it decides, not a conditional
  expression per value or a second `if` on the same test. A flag naming the test (`bounded`) may
  be read again on the next line.

### Classes

- **Concepts:** one class per concept a reader should hold apart (a format family, a
  distribution).
- **Methods:** take `self` if they call another method of the class or read instance state,
  unless they run before an instance exists (a validator); otherwise class or static, as use
  needs.
- **Helpers:** a helper or constant used by one class lives on it; module functions are for what
  spans classes.
- **Pipelines:** a class if it holds state (a cache, a run directory), else module functions.
- **Data classes:** hold their fields and the checks across them; their builder is a module
  function beside them, unless it is an alternate constructor from an outside format
  (`from_pandas`), which is a classmethod.
- **Base classes:** hold a skeleton their subclasses inherit: fields, methods or checks. Classes
  grouped only by an `isinstance` check are a union alias, not an empty base.

### Arrays and tensors

- **Shapes:** commented inline on the line that returns them (`# (b, n, d)` for b datasets of n
  rows and d columns), never in a docstring, and left out where the line spells them out
  (`np.full((b, n), np.nan)`).
- **Reshaping:** `einops` where the package depends on it; never mutate a reused array in place.
- **Vectorization:** broadcasting and advanced indexing, not loops; batch over datasets.
- **Shape letters:** one lowercase letter per counted quantity that recurs across modules and
  reads clearly, in shape comments and count variables: `b` datasets (the batch), `n` rows, `m`
  groups, `s` draws, `d` columns or fixed effects, `q` random effects, `p` model parameters, `k`
  a categorical column's levels. Any other count takes a short name (`chunk`, `levels`). No
  letter counts two quantities; a repository lists its own letters in its part. A name a file
  format or outside convention fixes (Stan's `N` and `J`, a file's `K` column) keeps its
  spelling.
- **Randomness:** every draw takes an explicit generator or key; nothing reads global random
  state.
- **Scalars:** a scalar a config holds or an array computation reads is a Python `int` or
  `float` with `math` arithmetic, since a numpy float64 scalar promotes a float32 array to
  float64.

## File layout

```python
"""prior.py defines the prior over a GLMM's parameters and how it is sampled.

contents:
---------
Hyperparameters   the prior's scales per family
Prior             draws fixed effects and variance components
"""

# =====================================================================================
# default hyperparameters
# =====================================================================================
# the scales every prior falls back to when the specification names none.
```

- **Module docstring:** one sentence on what the module defines, optionally a short paragraph on
  how, then a table of contents in file order, one line per public class or function with its role,
  none for a module with only one. A module whose steps run in sequence lists them instead as a
  `pipeline:`, numbered in run order, each function first and then what it does
  (`3. connect   returns the graph`). A module whose why is not obvious replaces the paragraph
  with a short pyramid for a newcomer to the repository: what it offers and why, then how. Who
  imports it is the [map](#modules)'s.
- **Self-contained:** the module docstring explains each word of the project at its first use
  (`the run file (i.e. the YAML file with the settings of a run)`). If the module defines a file
  or a section of one, it shows a short example and says in words what the example means. It
  leaves out what the module avoids or doesn't import.
- **Banners:** `# ====` for globals, classes and main, `# ----` for subsections, named in plain
  words, plus one comment line on why the section exists if neither the name nor a class
  docstring below says it.
- **Order:** the constants, aliases and data classes several steps use come first, each after any
  function it is built from, but a data class that one function returns sits just before it.
  Then the classes and public functions bottom up, each after the ones it uses, and each followed
  by the steps it calls in run order, under a `# ----` banner naming the pipeline or its stage
  (`url -> archive -> tree`). A step two public functions call follows its first caller, or, in a
  module without a pipeline, joins the other shared steps under their own banner after the public
  functions.
- **Scripts:** `__main__` reads as the run's table of contents; for a pipeline class it creates
  the class and calls its steps (`puller = Puller(); puller.get_survset(); ...; puller.flush()`).

## Comments and docstrings

- **Sentences:** short and plain, one idea each, with a subject and a verb. Comments start in
  lower case; docstrings are capitalized.
- **Line breaks:** a docstring parts its ideas into paragraphs, and the sentences of a paragraph
  run on. A line breaks between phrases, within the column limit.
- **Docstrings:** only where behavior or design is not obvious: one or two plain sentences that
  start with what the function does or returns and leave out what the code shows, never a chain
  of `;` clauses. Detail goes into inline comments that say why.
- **Sources:** cited in a comment: a paper link, or the authors, year and equation number for a
  formula in APA style (`(Salimans & Kingma, 2016)`, `(Durkan et al., 2019, eq. 4)`); a link
  for code or a method it follows.
- **Config docstrings:** a config or data class's docstring introduces the concepts its fields
  name, a short bullet each. A field's detail goes into a short trailing comment, required where
  its name does not say what it is.
- **Checks:** a block of checks opens with one plain sentence on what it checks, unless its error
  messages say it at a glance.
- **No history:** comments explain the code, not its history: the case behind a rule goes to the
  test that pins it, a definition to `GLOSSARY.md`, how it was decided to an ADR. Code states its
  rules without citing an ADR.
- **Embedded scripts** (an R snippet): a one-sentence comment above, one statement per line.

## Tests

- **Test first:** the failing test, then the minimal code.
- **Property tests:** `hypothesis`.
- **Layout:** mirrors the source: one `test_<module>.py` per module, each test named as a
  sentence (`test_<what_holds>`), fixtures in a `fixtures/` beside them.
- **Purpose:** a sentence or two on why each test exists, unless obvious.
- **Body:** bind the object under test, then call it; small named helpers, not lambdas or
  repeated comprehensions.
- **No self-checks:** assert nothing the object checks itself: no shape its data class
  validates, no control that rebuilds what the call just built.
- **Tables:** cases of one check are one parametrized table, each case's reason in its id.
- **Cross-checks:** names listed in two modules (a `Literal`, a catalog, a table's columns) are
  checked against each other by a test, never at import.
- **Slow tests:** a test of a second or more is marked `slow`, which a plain `pytest` deselects
  (`addopts = "-m 'not slow'"`) and CI runs with `-m slow`. A test that needs the cluster's data
  or compute is marked `cluster` instead, deselected alike, and runs there.
- **Coverage:** no gate.

## Docs

Markdown meets the same bar as code: simple, read top to bottom.

- **Bullets:** short, essentials first, detail in an appendix or a linked file.
- **Living rules:** next to the method they govern.
- **Counts:** in generated files (a `SUMMARY.md`), never in prose.
- **README:** for users, one screen. Its links are absolute to `main`, so they render off GitHub
  too (on PyPI).
- **ADRs:** readable, without bloat. Edited in place until a release carries them, then changed
  only by a dated amendment.

## Data

- **Raw data:** never overwritten.
- **Witnesses:** a default, an edge or a share is read off the data collections and surveys at
  hand (a registry, a practice survey) before it is guessed, and cites its witness. Where none
  exists and one pays off, gather the data first.
- **Large data:** streamed or lazily loaded if it would not fit in memory.
- **Figures:** PDF, never PNG or JPG. Existing vector files convert to SVG; a PDF is never
  rasterized.

## Lab notes and experiments

- **Lab notes:** `lab/YYYY-MM-DD-slug/`, one small design choice: its notebook with outputs and
  any PDFs, indexed in `lab/README.md` with the decision. Private: `lab/` is in `.gitignore` and
  nothing imports from it.
- **Experiments:** `experiments/`, rerunnable scripted studies, tracked and public, rerun with
  flags, never one-off. A lab note moves here once something public rests on it: a released
  behavior, an ADR's reason or a paper's number.
- **Setup first:** the evaluation setup (data, splits, metric, seeds, planned runs) is listed with
  each choice's source (a paper, a default, the issue's decision) and fixed before the first
  result.
- **Setup lock:** the code records the setup at the first run and refuses a run that differs, so
  a changed setup starts a new study.
- **Baseline:** the first run is the plain method or the published configuration, and every
  result is reported against it.
- **Comparability key:** each record carries a hash of the data content, splits and metric, and
  results are ranked against each other only under one key.
- **Planned runs:** every planned run runs and is reported; none is dropped or stopped early for
  its result.
- **No snooping:** a choice read off the scored data (a feature, a threshold, a ranking against
  the target) is fit inside the training split or tried as a run of its own.
- **Records:** every run, failures included, appends one line with its config, commit and scores
  to a JSONL file; tables and leaderboards are generated from it, never edited.
- **Exact reuse:** a later study builds on a run by loading its recorded config, never by
  rebuilding it from a description.
- **Estimate labels:** a score names the data it comes from: cross-validation on the training
  data, a held-out set or fresh simulations.
- **Optimism:** a step tuned on the data it is scored on (a threshold, a calibration) is labeled
  as reading high next to its score.

## Notebooks

- **Reader:** knows the field but not the repository: no project vocabulary, every abbreviation
  spelled out at first use.
- **Length:** a 5-15 minute read, like the main body of a paper; what would go into its appendix
  stays in the report file, the issue or the docs.
- **Scope:** only what the figures and the decision need; implementation details, fixed bugs and
  caveats that leave the result unchanged belong in the code or the issue.
- **Sentences:** short and plain, one per line of the source, without a `<br>` between them.
- **Bullets:** a bold label and one fact; a second fact is a second bullet.
- **Summaries:** a result's verdict and its reason, without the numbers its table or figure
  shows, which the conclusion's table carries.
<!-- end of shared conventions -->

## In tabdgp

The words are [`GLOSSARY.md`](../GLOSSARY.md)'s.

### Tooling

- Python 3.12 and newer, developed on 3.14, CI on both. The floor rises only when a
  dependency or a language feature needs it, never past the oldest version
  [SPEC 0](https://scientific-python.org/specs/spec-0000/) supports.

### Modules

The modules form layers: each arrow points to a module that imports it, and no import points back.

```
field -> scm -> column -> graph -> mechanism -> dataset
                column -> covariates -> outcome -> dataset
                column -> likelihood -> prior -> outcome
                column -> covariates -> outcome -> summary
realism, summary (imported by nothing in src/)
```

| module | owns | imported by |
|---|---|---|
| `field` | `Hyperprior`, the base of `Scm`, `Glm` and `Glmm`: how a field is a point or a distribution, its kind and bounds, its resolution to a point within given bounds, shares over named categories in their default's order | prior, scm, column, likelihood, the package's `__init__` |
| `prior` | the hyperpriors `Glm` and `Glmm`, their fields and their defaults and which fields each factor resolves, y's family as stated and its shape, the family's default shape and the link's default τ drawn per dataset unless one is stated, the stated prior drawn over named blocks (a block's variance per coefficient at scale 1 and its groups): β's family, the intercept's location, each slope's location, each block's scales from its budget, shared or per coefficient by a gate per block, the split between the fixed block and the factors, the families of σ_α and σ_ε apart, each factor's LKJ shape, each parameter's family drawn with its locations and scales; `Prior`, which draws the parameters from that prior without the hyperprior, the sd families' draws and the LKJ C-vine; nothing about columns | outcome, the package's `__init__` |
| `scm` | `Scm`, the SCM's hyperprior: the dataset's fields and their defaults, an integer truncated at another field's value, the presets, the stated columns (each covariate's type and k, and y's, stated whole) and the fields they replace, whether the SCM draws y, whether the graph draws edges among the covariates and the latent nodes (the dependence), y's type shares and noise scale, and which fields each column, node or grouping factor draws, by marginal family for a continuous or count column | column, graph, mechanism, dataset, the package's `__init__` |
| `column` | the design-column budget, the post-hoc types and the type `count` with its `poisson` marginal: each column's name, type, k (stated or drawn) and own parameters, what its metadata guarantees, and its values: a sample of its marginal family or its codes, placed by its node's ranks; the outcome as the column `y` with role `outcome`, minted last outside the budget under the SCM; a column a model wrote or a table brought, without a marginal or parameters; the grouping factor as a column, its relation, size draw and codes, and `Grouping`, the unit arithmetic (a unit's chain, the broadcast between units) | graph, mechanism, covariates, likelihood, outcome, dataset, summary |
| `graph` | the generating graph: the Cauchy DAG over latent and observed nodes, the block bonus, each node's unit and the mask on edges out of its chain and, under `dependence='none'`, into any node but y, the order (the grouping factors, then the units in the factors' order, the row last, latent before observed within a unit, the outcome last of all at the row), each node's family, activation and scales, the outcome's noise scale from its own field, a row-unit node's group share and group factor, and what the graph guarantees | mechanism, dataset |
| `mechanism` | how a node's values follow from its parents and its noise, at a unit: linear and MLP families, the parents read at the unit, relative noise, the z-score at the node's own unit, and a row-unit node's group part and row part mixed by its group share | dataset |
| `covariates` | what a model reads: `Covariates` (the observed columns at the rows, their metadata, the grouping and the score), what they guarantee, their design matrix `Design` by `to_design`, the covariate columns coded by type, and a table's through `from_pandas`, each column's metadata inferred or declared and checked against its values; the checks that a set of columns has one length and each column its metadata | outcome, dataset, summary, the package's `__init__` |
| `likelihood` | the distribution y is drawn from: y's families, `Family`, each with its canonical link and y's column: Gaussian, Bernoulli and Poisson, and Student-t, negative binomial, latent-noise Bernoulli, Gamma and beta, each drawn with its shape, whose default `SHAPES` holds; a draw at any η without failing, a count saturated at int64's largest, y of a Gamma or beta held inside float32's open range | prior, outcome |
| `outcome` | what the SCM or a model returns: `Outcome` (the columns it writes and their metadata, a model's subclass adding its ground truth), what it guarantees, `Model`, and a model's outcome through `run_model`: a study's model called and its result checked at the covariates' rows, or the GLM or GLMM drawn (a GLMM only on covariates with a factor), on the covariates' design matrix, each factor's random terms within its budget, η, a deviation only on covariates with a score, and `GlmOutcome` or `GlmmOutcome`, holding y's family, link and shape, the prior and the parameters, with the parameters' raw-scale views | dataset, summary, the package's `__init__` |
| `dataset` | the pipeline and its output: the key's seed sequence and its generator, threaded through the modules in a fixed order, the grouping before the graph, nodes joined to columns by name, every column and latent node broadcast to the rows last, and what one draw returns, its covariates with the score and the SCM's outcome, its columns the grouping factors first and y last, with the view `to_pandas`; `model_outcome`, a model's outcome on drawn or given covariates from the key's first child stream | the package's `__init__` |
| `summary` | how a table becomes its summary vector, a real table like a drawn one: the axes by name and in order (single column, between covariates, outcome alone, between covariates and outcome), which statistics each type's columns enter by and their aggregate (median, maximum or minimum), a pair's relation (\|ρ\| on ranks, η of the ranks over a categorical's levels, Cramér's V) and the same corrected for chance, the dependence of numeric covariates that ρ misses (ξ less ρ²), the condition index with each covariate as its span, the leverage (Mardia's kurtosis of the continuous and count columns' normal scores), NaN where a table cannot show an axis | the caller, outside `src/` |
| `realism` | how two samples of summary vectors are compared: pooled ranks (missing value coded as −1), a random-forest C2ST whose folds and permutation null keep each source whole, Wasserstein-1 distance over ranks per axis, containment bands; how paired draws are compared with their real table: its rank among them per axis (bias and dispersion), a table's reach (its mean distance to the nearest real tables of other sources, each axis ranked among them, an axis only one of two tables shows at 1) and the share of draws within their real table's reach (fidelity), and its distance to its nearest draws, ranked among each draw's distance to its nearest other draws (diversity), each measure 0 if the draws are as good as the real table and judged by one tolerance, an axis that fewer than 30 real tables show undetermined; the four measures read in their order by `judge` | the caller, outside `src/` |

### Changing code

- [`CONTRIBUTING.md`](../CONTRIBUTING.md#pull-requests)'s three rules hold: the defaults are
  what the realism checks certify, code is written from scratch, nothing comes from downstream.

### Code

- A default the hyperprior guesses is a round number; only a fitted one carries more digits.
- A draw is named before it is cast or transformed. The Bernoulli idiom `rng.random() < share`
  counts as one draw.
- Letters of its own: `v` counts nodes, `f` grouping factors, `e` the elements of a unit, `c`
  a node's parents (its direct causes) and `u` distinct values. In a realism check, `b` counts the
  real tables, `s` the draws of each and `p` the axes, as in BayesVet.
- One marker for a missing value in a dataset's columns: `None`, in a list of Python scalars,
  never NaN in an array. A summary vector marks a missing statistic as NaN, since it is a float
  array.

### Comments and docstrings

- **Tone:** docstrings and comments explain the code like we would to a colleague. We say what we
  do and why in short sentences, with "we" as the subject and plain verbs. A reason follows with
  "as" or "so", and examples and asides go into parentheses ("(e.g. a U-shape)"). In a longer
  function, the comments of its steps open with "first", "then" and "finally".
- **Concepts first:** a module docstring introduces the concepts a reader needs in the field's
  words, before it lists the names or the steps.
- **Values explained:** the docstring of a statistic says what it tells us, then what its typical
  or extreme values mean. Its formula follows as a paragraph of its own, unless the code shows it
  at a glance. An example, before and after:

  ```python
  """Mardia's kurtosis of the continuous and count columns' normal scores,
  over its normal value r(r + 2) at the scores' rank r:
  how far a few rows lie from the rest jointly.
  """

  """Returns whether a few rows lie far from all others, over all numeric covariates jointly.
  It is about 1 if the covariates are jointly normal, and above 1 if a few rows lie far out.

  We use Mardia's kurtosis (Mardia, 1970) relative to its value under a multivariate normal. We
  measure it on the normal scores of the columns, as the tails of a single column already have
  axes of their own.
  """
  ```
- A mechanism that scamd or TabICL's prior inspired says so in a comment.
- Code in `src/` names no consumer (such as metabeta).
- A comment or docstring names an override's value as code (`dependence='none'`), not in words.
- The four measures of realism take no article ("diversity is 0", not "the diversity is 0").

### Tests

- `tests/` mirrors `src/`.
- Unit tests for every mechanism: marginal ranges, the coded shapes, determinism under a fixed
  generator, every override honored, the flat case as zero factors.
- The realism checks against real tables (the schema check and the content check) carry the
  `slow` mark and fixed seeds.
- The names checked across modules include a shares field's categories and the per-column and
  per-node fields. Names listed twice in one module are checked by a test, if at all.

### Docs

- `README.md`: badges, a tagline, a short what and why, highlights of what the release does,
  install, a quickstart box and its output per entry point (a draw, a model's outcome),
  planned, contributing, license.

### Explaining the design

How the docs and the paper explain TabDGP to a reader with only a vague idea of it:

- Top down, one level before the next: why it exists, the concepts it needs, the blueprint
  (the modules and how they work together), then the detail.
- Short plain sentences, one idea per bullet; a term defined before it is used, in
  `GLOSSARY.md`'s words; an acronym spelled out at its first use.
- An abstract mechanism gets a worked example small enough to check by eye (three values
  through rank matching).
- A design choice names the alternatives considered, the verdict and why, as a table when
  there are several, each citing its source: an ADR, the spec, an issue.
- A choice without a recorded reason says so ("a guess, to be fitted") instead of
  inventing one; an opinion is marked as one, apart from the facts.
- What is left out says where it lives: a GitHub issue, an appendix.

### Data

- The real tables the realism checks read come from a pinned version of their source (e.g.
  mixedbench). Their summary vectors are measured here and never edited by hand.

### Lab notes

- `lab/` stays local and untracked.
