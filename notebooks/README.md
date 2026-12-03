# Notebooks

| Folder | What it is | Needs |
|---|---|---|
| `figures/` | Five notebooks: `Figure2`, `Figure3`, `Figure4`, `Table1`, `SI_Figures` (paper item to section: table in the top-level README). Each section is an original analysis notebook with only the Lumerical reads replaced by `figdata.fsp_result(...)`, which returns the same arrays from `results/<set>/spectra.csv`, and starts with a reset cell so it runs as in a fresh kernel. Cells that fail in the original notebooks (leftovers) are kept as comments with the reason. Outputs kept: the figures. Files are written to `figures/` at the repository root. | Python environment; a CUDA GPU for Figs. 2c, 3d, 3e, 4d and SI Fig. S2 (the original code loads or moves models to `'cuda'`; tested: without a GPU these sections fail and the others run). No Lumerical. |
| `workflows/` | Historical notebooks that generated the designs, fine-tuned the models and ran the RL loops; `workflows/figure_data/` holds the original notebooks that extracted figure inputs from `.fsp` files. Kept for provenance; several inputs they used are not part of the release. | GPU; Lumerical for building/simulating designs |
| `dataset/` | Notebooks that generated the METASTRINGS corpus and the FDTD dataset, and the mesh study. | Lumerical for the FDTD parts |

Run the first cell of a figure notebook, then either all cells or one section. Each section's setup cell finds
`config.py` by walking up from the working directory. Approximate run times on the test machine: `Figure2` about 5 min
(Fig. 2c pairwise edit distances), the others under 2 min.
