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

## Data

The input data are archived on Zenodo: https://doi.org/10.5281/zenodo.25497421

Download the files into `data/` without renaming them; the notebooks load them
by fixed paths such as `../data/mesh_wm.ply`. See [data/README.md](data/README.md)
for the list of files and which notebook uses each.

## Notebooks

Run the notebooks in `notebooks/` in numerical order. Each one reads from
`data/` or from the output of an earlier notebook.

| Notebook | Purpose |
|---|---|
| `01_preprocessing_mesh_remaking` | Remesh the two original boundary surfaces |
| `02_preprocessing_tracks_from_bigtrace` | Convert BigTrace traces into tracks between the two surfaces |
| `03_vector_field_prediction` | Fit the vector field to the tracks and save a checkpoint |
| `04_uvt_point_analysis` | Follow points along the field to both surfaces and map them to (u, v, s) coordinates |
| `05_linear_speed_fitting` | Fit the linear speed model on the output of notebook 04 |



## Layout

- `src/morphotrack/` — the Python package (importable modules)
- `notebooks/` — analysis notebooks, numbered in pipeline order
- `data/` — input data, downloaded from Zenodo (not tracked by git)
