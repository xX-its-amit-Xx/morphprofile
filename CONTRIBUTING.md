# Contributing to morphprofile

Thanks for your interest in improving **morphprofile**! This document explains
how to set up a development environment, run the tests, and follow the project's
conventions. By contributing you agree that your contributions are licensed
under the project's **GNU GPL v3.0** license (see `LICENSE`).

## Setting up a development environment

morphprofile targets **Python 3.11+**. Pick one of the two workflows below.

### Option A — pip + virtualenv

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip

# Core package + test tooling:
pip install -e ".[dev]"

# Optional: add the heavy "full" extras (lightgbm, shap, umap-learn,
# pycytominer). These are not required for most development:
pip install -e ".[full]"
```

### Option B — conda

```bash
conda env create -f env.yml
conda activate morphprofile
```

The conda environment installs the full optional stack (including `pycytominer`
via pip) plus an editable install of the package.

## Running the tests

Tests use `pytest` and only depend on the built-in synthetic dataset — **no
network access or data download is required**.

```bash
# Full suite:
pytest

# Skip slow tests (the default fast loop, and what CI runs):
pytest -m "not slow"

# With coverage:
pytest -m "not slow" --cov=morphprofile --cov-report=term-missing
```

### Test markers

- `slow` — longer-running tests; deselect with `-m "not slow"`.
- `needs_full` — requires the optional `full` extras
  (`lightgbm`/`shap`/`umap-learn`/`pycytominer`). These tests use
  `pytest.importorskip` and are skipped automatically when the extras are
  absent, so the core suite always passes on a minimal install.

## Generating the demo data

The example config (`examples/example_config.yaml`) points at a synthetic
feature table that is **not** committed. Regenerate it with either:

```bash
python examples/make_example_data.py            # -> examples/data/synthetic_features.parquet
morphprofile make-example-data examples/data/synthetic_features.parquet
```

## Code style

- Format and lint with **[ruff](https://docs.astral.sh/ruff/)**
  (`line-length = 100`, `target-version = py311`):

  ```bash
  pip install ruff
  ruff check .
  ruff format .
  ```

- Match the existing module conventions:
  - `from __future__ import annotations` at the top of every module.
  - Type hints on public functions; **numpy-style** docstrings.
  - An explicit `__all__` list per module.

## Optional-dependency policy

morphprofile must stay **import-light**: `import morphprofile` works on a
core-only install. Therefore:

1. **Lazy-import** heavy/optional dependencies (`lightgbm`, `shap`,
   `umap-learn`, `pycytominer`) *inside* the functions that use them — never at
   module top level.
2. Guard optional imports with a clear `ImportError` message **or** a graceful
   fallback. In particular, the normalization path must provide a working
   numpy/scikit-learn fallback when `pycytominer` is unavailable.
3. Any new test that needs an optional dependency must `pytest.importorskip`
   it and (where appropriate) be marked `needs_full`.

## Reproducibility

Thread `random_state` / `seed` from the config through every stochastic step.
For figures, use the non-interactive `Agg` backend, never call `plt.show()`,
and always `plt.close(fig)` after saving (honoring `output.figure_format` and
`output.dpi`).

## Pull requests

1. Create a feature branch off `main`.
2. Keep changes focused; add or update tests for behavioral changes.
3. Ensure `pytest -m "not slow"` and `ruff check .` pass locally.
4. Open a PR against `main`; CI runs the test matrix (Python 3.11 and 3.12) and
   a ruff lint job.
