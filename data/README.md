# Data

This directory is not tracked by git. Download the files from Zenodo
(https://doi.org/10.5281/zenodo.25497421) and place them here without renaming them.

| File | Contents | Produced by | Read by |
|---|---|---|---|
| `mesh_pia_original.ply` | Original mesh of the first boundary surface | Zenodo | 01 |
| `mesh_wm_original.ply` | Original mesh of the second boundary surface | Zenodo | 01 |
| `mesh_pia.ply` | Remeshed first surface | 01 | 02, 03, 04 |
| `mesh_wm.ply` | Remeshed second surface | 01 | 02, 03, 04 |
| `tracks_dense.npz` | Tracks running between the two surfaces | 02 | 03 |
| `vhat_field_checkpoint.pth` | Trained vector field and its normalization bounds | 03 | 04 |
| `rRNA.csv` | Point coordinates, in columns `centroid-0`, `centroid-1`, `centroid-2` | Zenodo | 04 |

Files marked "Zenodo" cannot be regenerated from this repository. The others
are included in the archive for convenience and are overwritten when the
notebook that produces them is run.

Notebook 02 additionally needs the trace table exported from BigTrace
(`*.xml_traces.csv`), which is not part of the archive.
