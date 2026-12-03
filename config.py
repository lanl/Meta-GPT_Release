"""Single place for every path the code and notebooks use.

All paths are relative to the repository root. Two optional environment variables override defaults:

  METAGPT_LUMAPI       folder containing Lumerical's lumapi.py
                       (default: C:/Program Files/Lumerical/v232/api/python)
  METAGPT_FSP_ARCHIVE  folder holding the original .fsp simulation files (not included; only the historical
                       notebooks open them; the figure notebooks use these paths only as names)

Nothing here changes what any model or analysis computes; it only says where files live.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# code
SRC = REPO_ROOT / "src"
SRC_METAGPT = SRC / "metagpt"          # MetaGPT.py (model + tokenizer), EvalMetasurface.py (parser/FDTD builder), train.py
SRC_SURROGATE = SRC / "surrogate"
SRC_REVISION = SRC / "revision"
LSF = REPO_ROOT / "scripts" / "lumerical" / "master script.lsf"

# data
DATA = REPO_ROOT / "data"               # master_strings.pt, master_absorption.pt, master_wavelength.pt
MATERIALS = DATA / "materials"          # Pastrnak-o.csv (AlN optical data used by the FDTD builder)
PRETRAIN = DATA / "pretraining"         # vocab.pt, token_list.pt; input_x.pt is a separate file (see README.md)
BENCHMARK = DATA / "benchmark"          # benchmark_splits.csv, benchmark_manifest.json
FIGURE_INPUTS = DATA / "figure_inputs"
VOCAB = PRETRAIN / "vocab.pt"

# models and results
CHECKPOINTS = REPO_ROOT / "checkpoints"
RESULTS = REPO_ROOT / "results"         # one folder per simulated set: designs.csv, spectra.csv, target.csv
FIGURES_OUT = REPO_ROOT / "figures"     # figure notebooks write here
OUTPUTS = REPO_ROOT / "outputs"         # new training runs / generated files

# external
LUMAPI = Path(os.environ.get("METAGPT_LUMAPI", r"C:/Program Files/Lumerical/v232/api/python"))
FSP_ARCHIVE = Path(os.environ.get("METAGPT_FSP_ARCHIVE", REPO_ROOT.parent / "fsp_files"))

# Inputs that the original (historical) notebooks referenced but that are not part of this release.
# Paths below this folder do not exist.
UNAVAILABLE = REPO_ROOT / "_not_distributed"


def add_src_to_path():
    """Make `import MetaGPT`, `import EvalMetasurface`, `import train` work from anywhere."""
    import sys
    for p in (SRC_METAGPT, REPO_ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def add_lumapi_to_path():
    import sys
    if str(LUMAPI) not in sys.path:
        sys.path.append(str(LUMAPI))
