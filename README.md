# Meta-GPT

Meta-GPT is a generative transformer for the inverse design of metal–dielectric–metal metasurface absorbers. It is
pretrained on a large corpus of **METASTRINGS** and fine-tuned on METASTRINGS paired with FDTD-simulated absorption
spectra, so that, given a target absorption spectrum, it writes METASTRINGS for structures that should have that
spectrum. Code and data accompany the article *Decoding the Metasurface Genome with Generative Language Models*.



**METASTRINGS** (METAsurface STRucture Interpretable Grammar Syntax) is a text representation of a metasurface. Example:

```
Au.Inf/SiN.50nm/Au.65nm|4&3.400nm|X.80.75_()_L.80.50;C.10_S.60_C.60;L.80.20_X.15.60_();C.90_S.40_H.90
```

- `Au.Inf/SiN.50nm/Au.65nm` — layer stack: substrate metal (semi-infinite) / dielectric spacer and thickness / patterned
  top metal and thickness;
- `4&3.400nm` — 4 rows × 3 columns of meta-atoms with a 400 nm period;
- rows are separated by `;`, meta-atoms by `_`: `S` square, `C` circle, `H` hexagon, `X` cross, `L` L-shape, with sizes
  in percent of the period, and `()` an empty cell.

The tokenizer (`MetaGPTTokenizer` in `src/metagpt/MetaGPT.py`) splits a METASTRING into the 694 tokens of
`data/pretraining/vocab.pt` (whole meta-atom geometries such as `X.20.90` are single tokens). The model sees a 50-point
absorption spectrum (400–2559 nm, `data/master_wavelength.pt[::16]`) at every token position.

## Repository layout

```
config.py                 every path used by code and notebooks (relative to the repository root)
environment.yml           conda environment (versions used to build and test this release)
src/metagpt/              MetaGPT.py (model + tokenizer), train.py (training helpers, validity check),
                          EvalMetasurface.py (METASTRING -> Lumerical geometry builder), inference.py (sampling loop)
src/surrogate/            surrogate-solver variants used for RL with a surrogate reward
src/revision/             scripts for SI Figs. S9-S11 (hold-out model, parameter-encoding model); see its README.md
scripts/quickstart_generate.py   generate METASTRINGS for a target spectrum (CPU, no Lumerical)
scripts/training/         Lightning-Fabric pretraining / fine-tuning scripts (GPU)
scripts/lumerical/        master script.lsf (Lumerical functions used by the geometry builder)
data/                     master_strings.pt, master_absorption.pt, master_wavelength.pt (20,000 labelled designs),
                          materials/, benchmark/ (revision split), figure_inputs/ (small inputs of figure notebooks)
data/pretraining/         vocab.pt, token_list.pt; input_x.pt (560 MB tokenised pretraining corpus; separate file)
checkpoints/              released model weights (see below)
results/<set>/            per simulated set: designs.csv, spectra.csv, target.csv, README.md, inputs/
notebooks/figures/        Figure2/3/4, Table1 and SI_Figures notebooks; read results/*.csv; no Lumerical needed
notebooks/workflows/      original generation / fine-tuning / RL notebooks (historical; need Lumerical and a GPU)
notebooks/dataset/        dataset-generation notebooks (string corpus, FDTD dataset)
tests/test_smoke.py       CPU smoke test
```

## Installation

```
conda env create -f environment.yml
conda activate metagpt
```

The pinned PyTorch build is for CUDA 12.6; for CPU-only use install `torch==2.8.0` from PyPI instead.

## Quick start (no Lumerical, CPU is enough)

```
python tests/test_smoke.py                       # imports, checkpoint loading, tokenizer round-trip, one generated string
python scripts/quickstart_generate.py -n 5       # 5 METASTRINGS for the broadband absorber target
python scripts/quickstart_generate.py --target results/fig2e_dualband_baseline/target.csv
```

In Python:

```python
import sys; sys.path.insert(0, ".")
import config as C; C.add_src_to_path()
import torch
from MetaGPT import MetaGPTTokenizer
from inference import broadband_target, generate_text, load_finetuned

vocab = torch.load(C.VOCAB, weights_only=False)
tok = MetaGPTTokenizer(vocab)
model = load_finetuned(C.CHECKPOINTS / "finetuned_baseline" / "finetuned_model.pt")   # whole-model checkpoint
start = torch.tensor([tok.encode("<start>")])
print(generate_text(model, start, broadband_target().float(), tok, 70, vocab, device="cpu"))
```

## Checkpoints

| Folder | Model | Used for |
|---|---|---|
| `pretrained/` | foundation model pretrained on METASTRINGS only (`checkpoint.ckpt`: `{'model', 'optimizer'}` state dicts) | Fig. 2b, 2c |
| `finetuned_baseline/` | supervised fine-tuned Meta-GPT (whole model, `torch.load`) | Figs. 2d–e, 3, 4, Table 1, SI S2 |
| `finetuned_cot/` | chain-of-thought model (+ `CoT_Weights_Only.pth` state dict) | Fig. 4 |
| `finetuned_partial_cot/` | partial-CoT model | Fig. 4e, SI S7 |
| `rl_fdtd/` | after REINFORCE with Lumerical rewards (iteration 10) | Fig. 3 |
| `rl_surrogate/` | after REINFORCE with the surrogate reward (iteration 5) + reward history | Fig. 3e, SI S6 |
| `surrogate_solver/` | surrogate spectrum predictor | Fig. 3d, SI S4–S6 |
| `holdout_au_cross/` | retrained without any Au-top-layer + cross structures | SI S10 |
| `mixed_parameter/` | parallel parameter-encoding model | SI S9 |

`finetuned_model.pt` files are whole pickled models: `src/metagpt` must be on `sys.path` (`config.add_src_to_path()`)
so that the module `MetaGPT` can be found when loading.

## What needs Ansys Lumerical FDTD

Lumerical (commercial, not included) is needed only to:

1. build `.fsp` files from METASTRINGS (`src/metagpt/EvalMetasurface.py` with `scripts/lumerical/master script.lsf`;
   the `build` stages of `src/revision/generate_*_fsp.py`; the generation notebooks);
2. run FDTD simulations (on a workstation or cluster; cluster job scripts are site-specific and not included);
3. read `.fsp` files directly (`notebooks/workflows/`).

Set `METAGPT_LUMAPI` to Lumerical's `api/python` folder (default `C:/Program Files/Lumerical/v232/api/python`). Training (`scripts/training/`, `src/revision/train_metagpt_holdout.py`) needs a
GPU but not Lumerical. The RL loop with Lumerical rewards needs both.

## Reproducing the paper's figures and tables

The five notebooks in `notebooks/figures/` (`Figure2`, `Figure3`, `Figure4`, `Table1`, `SI_Figures`) run without
Lumerical and without the `.fsp` simulation files: simulated spectra come from `results/<set>/spectra.csv` via
`notebooks/figures/figdata.py`. Figures are written to `figures/`. Some notebooks run released models; the original
code loads or moves them to `'cuda'` in Figs. 2c, 3d, 3e, 4d and SI S2, so those need a CUDA GPU (marked GPU below;
tested: without a GPU these sections fail and the others run).

| Paper item | Notebook (`notebooks/figures/`) | Data |
|---|---|---|
| Fig. 2b pretraining loss | `Figure2.ipynb` | `checkpoints/pretrained/*_history.pt`, `checkpoints/finetuned_baseline/*_history.pt` |
| Fig. 2c validity / uniqueness / novelty / diversity (GPU) | `Figure2.ipynb` | `data/figure_inputs/fig2c/`, `data/pretraining/input_x.pt` (separate file), `data/master_strings.pt` |
| Fig. 2d short-wavelength target | `Figure2.ipynb` | `results/fig2d_shortwave_baseline` |
| Fig. 2e dual-band target | `Figure2.ipynb` | `results/fig2e_dualband_baseline` |
| Fig. 3b RL designs, 3c average absorption | `Figure3.ipynb` | `results/broadband_rl_fdtd`, `results/broadband_baseline` |
| Fig. 3d Lumerical RL vs surrogate (GPU) | `Figure3.ipynb` | `results/rl_fdtd_training_samples`, `data/figure_inputs/fig3d_rl_epochs`, `checkpoints/surrogate_solver` |
| Fig. 3e PCA (GPU) | `Figure3.ipynb` | `results/broadband_{baseline,rl_fdtd,rl_surrogate}`, `checkpoints/` |
| Fig. 4b validation loss, 4c MAE | `Figure4.ipynb` | `results/broadband_baseline`, `results/broadband_cot`, `checkpoints/finetuned_*` |
| Fig. 4d attention map (GPU) | `Figure4.ipynb` | `checkpoints/finetuned_cot/CoT_Weights_Only.pth`, `data/figure_inputs/fig4d` |
| Fig. 4e limited CoT tokens | `Figure4.ipynb` | `results/fig4e_cot`, `results/fig4e_partial_cot` |
| Table 1 | `Table1.ipynb` | `results/broadband_{baseline,rl_fdtd,cot}` |
| SI Fig. S2 (GPU) | `SI_Figures.ipynb` | `results/si_s2_validation_targets` |
| SI Fig. S3 | `SI_Figures.ipynb` | `results/rl_fdtd_training_samples` |
| SI Figs. S4–S5 | no notebook included | `checkpoints/surrogate_solver` |
| SI Fig. S6 | `SI_Figures.ipynb` | `results/broadband_*`, `checkpoints/rl_surrogate` |
| SI Fig. S7 | `SI_Figures.ipynb` | `checkpoints/finetuned_cot`, `finetuned_partial_cot` histories |
| SI Fig. S9 parameter encoding | `SI_Figures.ipynb` | `results/si_s9_parameter_encoding`, `results/broadband_baseline` |
| SI Fig. S10 held-out Au + cross | `SI_Figures.ipynb` | `results/si_s10_*` |
| SI Fig. S11 mesh convergence | `SI_Figures.ipynb` | `results/si_s11_mesh_convergence` |
| Table S1 vocabulary | — | `data/pretraining/vocab.pt` |

Figure numbers follow the article and its Supplementary Information. Each notebook has one section per paper item; each section starts
with a reset cell (runs as in a fresh kernel) and names the original analysis notebook it was made from.

## Simulation conventions (summary)

Spectra are `A = 1 - T('Transmission')` from a frequency-domain power monitor above two backward-propagating plane-wave
sources (0° and 90°, both enabled), 400–2600 nm, 800 frequency points, periodic x/y boundaries, PML in z, mesh accuracy 2,
linearly interpolated onto 800 wavelengths (400–2600 nm). Because the monitor is above the sources, this is 1 − R.

## Data availability

- In this repository: the 20,000 labelled designs and spectra used for fine-tuning (`data/master_*.pt`), the vocabulary
  (`data/pretraining/vocab.pt`), the model weights (`checkpoints/`), and the designs, extracted absorption spectra and
  targets of every simulated set used in a figure or table (`results/`).
- Provided as a separate file: `input_x.pt`, the tokenised METASTRINGS pretraining corpus (560 MB). Place it at
  `data/pretraining/input_x.pt`; SHA-256
  `b870937977ebb9335c7f7ae090977eb076e48f19620fe30382f5702d9793fe92`. It is needed only for pretraining
  (`scripts/training/submit_training.py`) and the Fig. 2c novelty metric.
- Not included: the Lumerical `.fsp` simulation files (the spectra extracted from them are in `results/*/spectra.csv`;
  `fsp_file` in `results/*/designs.csv` names the file each spectrum came from), the FDTD files of the training dataset,
  intermediate RL checkpoints, simulation logs and the experimental measurements. Some historical notebooks in
  `notebooks/workflows/` and `notebooks/dataset/` refer to such inputs; those paths point under `_not_distributed/`.

## Third-party software

Dependencies are installed from `environment.yml`; none is included here. They are permissively licensed (BSD, MIT,
Apache-2.0, PSF, MPL-2.0), except `pycairo` (LGPL-2.1 or MPL-1.1; Matplotlib's `cairo` backend, used by some figure
notebooks) and the optional `Levenshtein` package (GPL-2.0-or-later; only imported for the Fig. 2c novelty/diversity
metrics). **Ansys Lumerical FDTD** is commercial software and is not included; it is needed only to build, simulate or
open `.fsp` files.


## Copyright
LANL O# O5057

© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.
 
(End of Notice)

## BSD-3 License
This program is Open-Source under the BSD-3 License.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

	Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

	Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

	Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
