# climclusterpy documentation

Sphinx documentation, organised along the [Diátaxis](https://diataxis.fr/) framework.

## Layout

```
docs/
├── src/                 # Sphinx source (the documented site)
│   ├── conf.py
│   ├── index.rst
│   ├── tutorials/       # learning-oriented walkthroughs (runnable on synthetic data)
│   ├── howto/           # task-oriented recipes (install, modes, supervision, reconstruct)
│   ├── reference/       # curated API + CLI reference (autodoc of the public surface)
│   └── explanation/     # the science and design (methods, overview)
├── Makefile
└── requirements.txt
```

## Build

```bash
pip install -e '.[docs]'                    # sphinx + theme + the package (for autodoc)
sphinx-build -W docs/src docs/_build/html    # warnings are errors (the CI gate)
# or:
cd docs && make html                         # same, into docs/_build
```

Open `docs/_build/html/index.html`. `docs/_build/` is gitignored and rebuilt by CI.

## Conventions

- **NumPy-style docstrings** (napoleon is enabled).
- The reference documents a **curated public surface** — the `climclusterpy.api` facades
  and the public helpers they build on — via explicit `autofunction`/`autoclass`, not a
  recursive sweep over internal/research modules.
- Tutorials embed the runnable scripts under `examples/` via `literalinclude`, so tutorial
  code cannot drift from code that actually runs.
