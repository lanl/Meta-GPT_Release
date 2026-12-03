# si_s10_heldout_free

Held-out test: 200 designs from the hold-out model (trained without any Au-top-layer + cross structure) for held-out target spectra (whose structures have Au top + cross).

| | |
|---|---|
| Used in | SI Fig. S10 — notebooks/figures/SI_Figures.ipynb. The figure uses the first 180 completed runs (`in_si_s10_n180`). |
| Model | checkpoints/holdout_au_cross (src/revision/train_metagpt_holdout.py). |
| Generated / built by | src/revision/generate_holdout_fsp.py -> select_holdout_fdtd_subset.py -> prepare_holdout_upload.py. inputs/index_map.csv maps the 200 files to the 400 generated designs. |
| Target | inputs/targets.npz: one 50-point spectrum per target_dataset_index (target_id). |
| Designs | 200 .fsp files; 193 with FDTD results |
| .fsp files | not distributed; `fsp_file` in designs.csv names the simulation file of each spectrum |

## Files

- `designs.csv` — one row per .fsp file: `index` (row in spectra.csv), `fsp_file` (simulation file name, `<set>/...`),
  `original_fsp_name` (path in the original project folder), `metastring` (between <start> and <end>),
  `generated_string` (as saved by the generating notebook, including any CoT prefix), `target_id`, `status`
  (`ok` or the reason there are no results), and errors vs. the target:
  - `mse_50pt`, `mae_50pt`: absorption sampled at the 50 target wavelengths (spectrum[::16]) vs. the 50-point target
    (definition used by the revision analyses, SI Figs. S9-S10);
  - `mse_upsampled`, `mae_upsampled`: target linearly interpolated to master_wavelength[:-20] (400-2545 nm) vs. spectrum[:-20]
    (definition used by Figs. 2-4 and Table 1; note those notebooks name some MAE variables "MSE").
  Extra columns, where present, are described in the generating script/notebook.
- `spectra.csv` — one row per design with results (`index`), one column per wavelength in nm; values are absorption
  A = 1 - T('Transmission'). Grid: 800 points, np.linspace(lambda_min, 2600, 800) with lambda_min = 400 nm, i.e. the same grid as data/master_wavelength.pt.
- `target.csv` — target spectra (row per `target_id`, columns = the 50 wavelengths in nm).
- `inputs/` — files saved by the generating code (METASTRINGS lists, targets, index maps), unchanged.

## Extraction

Same as the paper notebooks: `temp = 1 - fdtd.transmission('Transmission')[::-1,0]`,
`wavelength = (c / fdtd.getdata('Transmission','f'))[::-1,0]*1e9`, then linear interpolation onto
`np.linspace(wavelength.min(), 2600, 800)`. The monitor named 'Transmission' sits above the backward-propagating
sources, so 1 - T is 1 - R. The .fsp files were only opened and read (SHA-256 unchanged after reading).

Spot check of this extraction against the simulation files: index 0: max |diff| 5.0e-09, stack matches METASTRING; index 96: max |diff| 5.0e-09, stack matches METASTRING; index 199: max |diff| 5.0e-09, stack matches METASTRING.

Files without results:
- Absorber_100.fsp (LumApiError: 'in transmission, no d-card named Transmission was found with the necessary data')
- Absorber_101.fsp (LumApiError: 'in transmission, no d-card named Transmission was found with the necessary data')
- Absorber_102.fsp (LumApiError: 'in transmission, no d-card named Transmission was found with the necessary data')
- Absorber_103.fsp (LumApiError: 'in transmission, no d-card named Transmission was found with the necessary data')
- Absorber_104.fsp (LumApiError: 'in transmission, no d-card named Transmission was found with the necessary data')
- Absorber_105.fsp (LumApiError: 'in transmission, no d-card named Transmission was found with the necessary data')
- Absorber_106.fsp (LumApiError: 'in transmission, no d-card named Transmission was found with the necessary data')

## Simulation settings

Read from si_s10_heldout_free/Absorber_0.fsp: mesh accuracy 2, mesh refinement 'conformal variant 0', x/y boundaries Periodic, z boundaries PML, simulation time 1e-12 s, auto-shutoff 1e-06; two plane-wave sources, 'p-pol' (0 deg) and 's-pol' (90 deg), both enabled, propagating backward (-z), 400-2600 nm; power monitor 'Transmission' with 800 frequency points. Geometry is built by scripts/lumerical/master script.lsf via src/metagpt/EvalMetasurface.py. Lumerical FDTD v232 (2023 R2) API was used to read the files.
