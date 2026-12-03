# Revision experiments (SI Figs. S9-S11)

Scripts behind the supplementary experiments. Run them from the repository root with the environment from
`environment.yml`; paths come from `config.py`, and new files are written under `outputs/`. The figures themselves are
regenerated from the released results by `notebooks/figures/SI_Figures.ipynb`; these scripts are only needed to redo the
experiments. Steps marked FDTD need Ansys Lumerical (`METAGPT_LUMAPI`); none of the scripts runs a simulation itself.

## SI Fig. S10: held-out combination (Au top layer + cross)

| Script | What it does | Needs |
|---|---|---|
| `train_metagpt_holdout.py` | Retrains Meta-GPT (pretraining + fine-tuning) with every Au-top + cross structure removed. Released result: `checkpoints/holdout_au_cross/`. | GPU; `data/pretraining/input_x.pt` (separate file) |
| `generate_holdout_fsp.py` | Generates designs with the hold-out model for three groups (held-out targets, ordinary targets, held-out targets with Au forced) and builds `.fsp` files. | GPU for generation; Lumerical for the build stage |
| `select_holdout_fdtd_subset.py` | Picks 4 designs per target (200 per group) to simulate. | — |
| `prepare_holdout_upload.py` | Copies the chosen designs into renumbered folders (0-199) for simulation and writes `index_map.csv`. | — |

Results: `results/si_s10_heldout_free`, `results/si_s10_ordinary_free`, `results/si_s10_heldout_au_prompt`.

## SI Fig. S9: parameter-list encoding vs. METASTRINGS

| Script | What it does | Needs |
|---|---|---|
| `prepare_benchmark.py` | Builds the dataset splits and the reversible parameter encoding (`data/benchmark/`). | — |
| `parallel_transformer_experiment.py` | Parameter encoding, spectra and shared helpers (imported by the scripts below). | — |
| `continuous_vector_pilot.py` | Model building block (`OriginalSizeBlock`) imported by `mixed_parameter_transformer.py`. | — |
| `mixed_parameter_transformer.py` | The parallel parameter-list model (categorical + continuous outputs). | — |
| `retrain_mixed_original_split.py` | Trains that model on Meta-GPT's 18,000 / 2,000 split. Released result: `checkpoints/mixed_parameter/`. `run_retrain_mixed_original_split_gpu.bat` launches it on Windows (set `PY` to the environment's `python.exe`). | GPU |
| `generate_mixed_broadband_fsp.py` | Samples 100 designs for the broadband target and builds their `.fsp` files. | Lumerical for the build stage |

Result: `results/si_s9_parameter_encoding`.

## Checks

| Script | What it does | Needs |
|---|---|---|
| `check_original_parser.py` | Checks a CSV of generated strings against the original tokenizer and geometry parser. | — |
| `gold_fit_check/check_gold.py`, `check_gold2.py` | Report which gold model an `.fsp` file uses and how well Lumerical's fit matches the material data. | Lumerical |

SI Fig. S11 (mesh convergence) has no script here: the original analysis of the five runs (mesh accuracy 1-5) is
`notebooks/dataset/Analyze Metasurface Mesh.ipynb`, and their spectra are in `results/si_s11_mesh_convergence/`.

Cluster job scripts are site-specific and are not included; `generate_holdout_fsp.py`, `select_holdout_fdtd_subset.py`
and `prepare_holdout_upload.py` write one only if you supply a SLURM template.
