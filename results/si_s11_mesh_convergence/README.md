# si_s11_mesh_convergence

One metasurface absorber simulated at Lumerical mesh accuracy 1-5 (not a model-generated set). spectra.csv uses the native 800-point grid (not interpolated), as in the original analysis.

| | |
|---|---|
| Used in | SI Fig. S11 — notebooks/figures/SI_Figures.ipynb. |
| Model | n/a. |
| Generated / built by | notebooks/dataset/Analyze Metasurface Mesh.ipynb (built from an absorber of the FDTD dataset). |
| Target | none (mesh accuracy 5 is the reference). |
| Designs | 5 .fsp files; 5 with FDTD results |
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
  A = 1 - T('Transmission'). Grid: native Lumerical grid (800 points, uniform in frequency).
- `target.csv` — target spectra (row per `target_id`, columns = the 50 wavelengths in nm).
- `inputs/` — files saved by the generating code (METASTRINGS lists, targets, index maps), unchanged.

## Extraction

Same as the paper notebooks: `temp = 1 - fdtd.transmission('Transmission')[::-1,0]`,
`wavelength = (c / fdtd.getdata('Transmission','f'))[::-1,0]*1e9`, then linear interpolation onto
`np.linspace(wavelength.min(), 2600, 800)`. The monitor named 'Transmission' sits above the backward-propagating
sources, so 1 - T is 1 - R. The .fsp files were only opened and read (SHA-256 unchanged after reading).

Spot check of this extraction against the simulation files: index 0: max |diff| 5.0e-09; index 2: max |diff| 5.0e-09; index 4: max |diff| 5.0e-09.

Files without results:
- none

## Simulation settings

Read from si_s11_mesh_convergence/AbsorberMesh_1.fsp: mesh accuracy 1, mesh refinement 'conformal variant 0', x/y boundaries Periodic, z boundaries PML, simulation time 1e-12 s, auto-shutoff 1e-06; sources: see .fsp; power monitor 'Transmission' with 800 frequency points. Geometry is built by scripts/lumerical/master script.lsf via src/metagpt/EvalMetasurface.py. Lumerical FDTD v232 (2023 R2) API was used to read the files.
