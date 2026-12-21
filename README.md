# morphotrack

Morphotrack version 2.

## Installation

Requires Python 3.10.16 or later. With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv sync --extra dev
```

This creates `.venv` with the exact package versions recorded in `uv.lock`.

Alternatively, with pip in an existing environment:

```bash
pip install -e ".[dev]"
```

pip does not read `uv.lock`, so the versions of indirect dependencies may differ.

## Layout

- `src/morphotrack/` — the Python package (importable modules)
- `notebooks/` — analysis notebooks, numbered in pipeline order
- `data/` — input data (not tracked by git)
