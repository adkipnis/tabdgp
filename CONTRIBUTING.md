# Contributing to TabDGP

Thank you for your interest. TabDGP is early stage and help is welcome.

## Ways to help

- **A real-data quirk the generator misses.** Open an issue naming the property, a public
  table that shows it and, if you can, how to measure it per column or per grouping factor;
  the quirk catalog grows through the measurement pass, never by hand.
- **A bug in a mechanism or a realism check.** Open an issue with the smallest example that
  shows it, or a pull request with a failing test and the fix.
- **A use case.** A model family or a simulation study that needs something the hyperprior
  cannot express: open an issue describing the dataset you cannot draw.

For anything bigger than a small fix, open an issue before writing code, so we can agree on
the approach first.

## Set up

You need [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/adkipnis/tabdgp
cd tabdgp
uv sync
uv run pytest               # the fast tests
uv run pytest -m slow       # the tests of a second or more
uv run pytest -m manual     # the content check, which CI doesn't run
```

## Find your way

```
src/tabdgp/     the package; each module's docstring says what it defines and how
tests/          mirrors src/, fixtures beside the tests
docs/adr/       the design decisions and why they were taken
docs/           the conventions
experiments/    the studies behind the design decisions and the realism checks
```

[`GLOSSARY.md`](GLOSSARY.md) defines the words (node, mechanism, hyperprior, override, quirk
axis, outcome node) and the covariate terms it shares with metabeta's glossary.

## Pull requests

- Branch off `main`, one change per pull request, linked to its issue.
- Add a test with each change; mark a test of a second or more `slow`.
- Run `uv run ruff format .` and `uv run pytest`. CI runs both.
- Please follow the style [conventions](docs/conventions.md).
- No AI slop allowed. If you use AI to assist you in coding (which you are welcome to), always
  make sure that you have read, reviewed, and understood your code.

Three rules keep the generator trustworthy:

- **The defaults change only through an issue.** The realism checks evaluate them, and downstream
  training corpora depend on them. Open an issue before you change a default distribution of the
  hyperprior, or a check's seed, bar or named gaps. The release notes record each change.
  Run the content check by hand after such a change, and after one to how a dataset is drawn
  or summarized.
- **Written from scratch.** scamd and TabICL's prior are read for ideas; no code is copied
  from either. A mechanism they inspired says so in a comment.
- **Nothing from downstream.** `src/` imports nothing from metabeta or mixedbench, but
  `experiments/` and the tests may import mixedbench (its registry, its lme4 fits).

## License

By contributing, you agree that your changes are released under [Apache-2.0](LICENSE).
