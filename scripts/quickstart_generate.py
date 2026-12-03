"""Generate METASTRINGS for a target absorption spectrum with a released Meta-GPT checkpoint (CPU, no Lumerical).

Examples (run from the repository root):
    python scripts/quickstart_generate.py                       # broadband absorber target, 5 designs
    python scripts/quickstart_generate.py -n 10 --seed 1
    python scripts/quickstart_generate.py --target results/fig2e_dualband_baseline/target.csv
    python scripts/quickstart_generate.py --checkpoint checkpoints/rl_fdtd/REINFORCE_model.pt

The target is a 50-point absorption spectrum on data/master_wavelength.pt[::16] (400-2559 nm). A target CSV in the
format of results/<set>/target.csv (first column target_id, then 50 values) can be given with --target.
Only strings that pass the original validity check (src/metagpt/train.py: check_validity) are kept, as in the paper's
generation notebooks. Simulating the designs requires Lumerical (see README.md).
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

C.add_src_to_path()
import numpy as np  # noqa: E402
import torch  # noqa: E402
from MetaGPT import MetaGPTTokenizer  # noqa: E402
from train import check_validity  # noqa: E402
from inference import broadband_target, generate_text, load_finetuned  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(C.CHECKPOINTS / "finetuned_baseline" / "finetuned_model.pt"))
    ap.add_argument("--target", default=None, help="CSV with a 50-point target (results/<set>/target.csv format)")
    ap.add_argument("--target-id", default=None, help="row of the target CSV to use (default: first)")
    ap.add_argument("-n", type=int, default=5, help="number of valid METASTRINGS to generate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tries", type=int, default=50, help="attempts per design before giving up")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    vocab = torch.load(C.VOCAB, weights_only=False)
    tok = MetaGPTTokenizer(vocab)
    reversed_vocab = {v: k for k, v in vocab.items()}
    model = load_finetuned(a.checkpoint, device="cpu")

    if a.target:
        rows = list(csv.reader(open(a.target, encoding="utf-8")))[1:]
        row = next(r for r in rows if a.target_id in (None, r[0]))
        target = torch.tensor([float(x) for x in row[1:]], dtype=torch.float32)
        assert target.numel() == 50, "target must have 50 values"
    else:
        target = broadband_target().float()

    start = torch.tensor([tok.encode("<start>")])
    for k in range(a.n):
        for _ in range(a.max_tries):
            with torch.no_grad():
                text = generate_text(model, start, target, tok, 70, vocab, device="cpu")
            if check_validity(text, vocab, reversed_vocab, tok):
                print(text.replace("<start>", "").replace("<end>", ""))
                break
        else:
            print(f"# design {k}: no valid string in {a.max_tries} tries")


if __name__ == "__main__":
    main()
