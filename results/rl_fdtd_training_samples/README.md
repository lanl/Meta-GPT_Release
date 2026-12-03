# rl_fdtd_training_samples

The 30 designs sampled at each of 15 REINFORCE iterations (batch_0..batch_14) of the Lumerical-reward RL run. `batch` = iteration.

| | |
|---|---|
| Used in | SI Fig. S3 and Fig. 3d — notebooks/figures/SI_Figures.ipynb, Figure3.ipynb. |
| Model | intermediate RL policies (only batch_10 is released: checkpoints/rl_fdtd). |
| Generated / built by | notebooks/workflows/target_spectra/Smooth Target Testing - RL.ipynb. METASTRINGS were not saved during RL; for batches 0-10 they were reconstructed from the .fsp geometry (data/figure_inputs/fig3d_rl_epochs, notebooks/workflows/figure_data/Figure 3 Latent Space (Extract Data) Final.ipynb). Batches 11-14 have no METASTRING. |
| Target | broadband absorber: 0.9 plateau with 0.5 at both ends, DCT-smoothed (keep 10 coefficients), 50 points on master_wavelength[::16] |
| Designs | 450 .fsp files; 450 with FDTD results |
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

Spot check of this extraction against the simulation files: index 0: max |diff| 5.0e-09, stack matches METASTRING; index 225: max |diff| 5.0e-09, stack matches METASTRING; index 449: max |diff| 5.0e-09.

Files without results:
- none

## Simulation settings

Read from rl_fdtd_training_samples/batch_0/Absorber_0.fsp: mesh accuracy 2, mesh refinement 'conformal variant 0', x/y boundaries Periodic, z boundaries PML, simulation time 1e-12 s, auto-shutoff 1e-06; two plane-wave sources, 'p-pol' (0 deg) and 's-pol' (90 deg), both enabled, propagating backward (-z), 400-2600 nm; power monitor 'Transmission' with 800 frequency points. Geometry is built by scripts/lumerical/master script.lsf via src/metagpt/EvalMetasurface.py. Lumerical FDTD v232 (2023 R2) API was used to read the files.
