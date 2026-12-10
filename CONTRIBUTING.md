# Contributing to climclusterpy

Thank you for considering a contribution. Bug reports, questions, documentation fixes and code
are all welcome. By taking part you agree to follow the [code of conduct](CODE_OF_CONDUCT.md).

## Reporting a bug or asking a question

Open an issue at <https://github.com/rimajj/climclusterpy/issues> and
pick the *Bug* or *Feature request* template. For a bug, please include:

- the `climclusterpy` version (`python -c "import climclusterpy; print(climclusterpy.__version__)"`),
  your Python version and operating system;
- the smallest code that shows the problem. If your own input files are large or private, try
  to reproduce the problem with the synthetic data from
  `climclusterpy.data.create_test_data`;
- the full error message and traceback.

## Setting up a development environment

```bash
git clone https://github.com/rimajj/climclusterpy.git
cd climclusterpy
python -m venv .venv && source .venv/bin/activate
pip install -e '.[all,test,dev]'
pre-commit install          # runs the lint checks on every commit
```

The light core (`pip install -e '.[test]'`) is enough for most changes; the extras add
metric learning (`[lmnn]`, PyTorch), ecoregion shapefiles (`[ecoregions]`), map plotting
(`[viz]`), SPEI and potential evapotranspiration (`[spei]`) and MPI (`[mpi]`). `[mpi]` only
lets the package recognise MPI ranks: the work is not split across them, and the public
functions refuse to run on more than one MPI process. `[features]` is the former name of
`[spei]` and still works. `[test]`, `[docs]` and `[dev]` hold the development tools.

To install the package from a checkout with conda-forge's GeoPandas and Cartopy, or with a
particular PyTorch build, install those first (see the installation page of the
documentation) and then run `pip install -e '.[lmnn,spei,test]'`.

## The two distributions

The repository builds two distributions with the same code and the same
`import climclusterpy`:

- `climclusterpy-base`: the code and the core dependencies. This is what
  `pip install -e .` installs.
- `climclusterpy`: `climclusterpy-base` plus PyTorch, GeoPandas and Cartopy (the
  `[lmnn]`, `[ecoregions]` and `[viz]` extras). Its project file is in `packaging/`.

`scripts/build_dists.sh` builds both into `dist/`. Install the full package from there with
`pip install --find-links dist climclusterpy`. Neither distribution is on PyPI yet; until it
is, the documentation tells users to install `climclusterpy-base` from the GitHub
repository.

## Checks every change must pass

```bash
ruff check .                # lint
ruff format --check .       # formatting (run `ruff format .` to fix)
pytest                      # the test suite, on small synthetic data
```

To check that the package still works without any optional dependency installed:

```bash
python scripts/check_bare_core.py
```

To build the documentation (warnings are errors):

```bash
pip install -e '.[docs]'
sphinx-build -W --keep-going docs/src docs/_build/html
```

Build it in an environment with only the `[docs]` extra: a full development environment
can hide an import that fails in the documentation job of the CI.

The tutorial scripts are in `examples/`. Each must run as written after a plain install
(no import from the repository, files written to `./tutorial_output`);
`tests/test_tutorials.py` runs every one of them in an empty folder. The tutorial pages in
`docs/src/tutorials/` include the scripts, so a change to a script shows on its page.

## Writing code

- **Public interface.** Everything importable from `climclusterpy` or listed in a
  sub-package's `__all__` (`climclusterpy.data`, `.features`, `.supervision`, `.clustering`,
  `.clustering.lmnn`, `.grid`, `.timeseries`, `.io`, `.preprocessing`, `.viz`) is public. Modules
  inside those packages are internal. A new public function must be added to its package's
  `__all__`, documented in `docs/src/reference/`, and tested.
- **Fail loudly.** Raise a specific exception with a message that says what is wrong and how
  to fix it. Do not catch broad exceptions to carry on with partial results, and do not fall
  back silently to a different behaviour.
- **Arguments without effect.** Check the arguments of a public function before it reads any
  input. Refuse a value that contradicts another argument, a misspelled option name, and an
  option set to something other than its default where the chosen mode does not use it. Do
  not refuse an option left at its default, even when it belongs to another mode (for
  example `seed=0` in a run that draws nothing).
- **Optional dependencies** are imported inside the functions that need them, and a missing
  one raises an `ImportError` naming the extra to install.
- **Docstrings** follow the [NumPy style](https://numpydoc.readthedocs.io/en/latest/format.html).
  Comments explain *why*, not *what*.
- **Tests** go in `tests/`, run on small synthetic data (never on files that only exist on one
  machine), and finish in seconds. Mark tests that need an optional dependency with the
  matching marker (`lmnn`, `geo`, `viz`) so the light-core test job can skip them.
- **Reproducibility.** Anything random takes a `seed` argument.

## Submitting a change

1. Fork the repository and create a branch from `main`.
2. Make your change with tests and, if users will notice it, an entry under
   `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
3. Run the checks above.
4. Open a pull request against `main` and describe what changed and why. GitHub Actions
   (`.github/workflows/ci.yml`) runs the same checks on every pull request.

Commit messages follow `type(scope): summary` (types: `feat`, `fix`, `docs`, `test`,
`refactor`, `build`, `ci`, `chore`), with a body that explains why.

## Releases

Versions follow [Semantic Versioning](https://semver.org/). A release is a tag `vX.Y.Z` on
`main`; the version is set in `src/climclusterpy/__init__.py` (and
`packaging/climclusterpy/pyproject.toml`, `CITATION.cff`), the changelog section is renamed
from `Unreleased` to the version and date, and the install commands in `README.md`,
`docs/src/index.rst` and `docs/src/install.rst` name the new tag
(`git+https://github.com/rimajj/climclusterpy@vX.Y.Z`; a test checks it).
