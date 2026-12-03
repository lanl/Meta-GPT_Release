"""CPU smoke test: imports, checkpoint loading, tokenizer round-trip, one generated METASTRING.

Run from the repository root:   python tests/test_smoke.py      (or: python -m pytest tests)
No GPU, no Lumerical, no network needed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

C.add_src_to_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402


def test_imports():
    import MetaGPT  # noqa: F401
    import train  # noqa: F401
    import inference  # noqa: F401
    from MetaGPT import MetaGPTv3, MetaGPTTokenizer  # noqa: F401


def test_tokenizer_round_trip():
    from MetaGPT import MetaGPTTokenizer
    vocab = torch.load(C.VOCAB, weights_only=False)
    tok = MetaGPTTokenizer(vocab)
    strings = torch.load(C.DATA / "master_strings.pt", weights_only=False)
    picks = [str(strings[i]) for i in (0, 1, 2, 1000, 19999)]
    picks.append("Au.Inf/SiN.50nm/Au.65nm|4&3.400nm|X.80.75_()_L.80.50;C.10_S.60_C.60;L.80.20_X.15.60_();C.90_S.40_H.90")
    for s in picks:
        ids = tok.encode(s)
        assert tok.decode(torch.tensor(ids)) == s, s
    assert len(vocab) > 600


def test_checkpoints_load():
    from MetaGPT import MetaGPTv3
    ck = torch.load(C.CHECKPOINTS / "pretrained" / "checkpoint.ckpt", map_location="cpu", weights_only=False)
    assert isinstance(ck, dict) and len(ck) > 0
    model = torch.load(C.CHECKPOINTS / "finetuned_baseline" / "finetuned_model.pt", map_location="cpu", weights_only=False)
    assert isinstance(model, MetaGPTv3)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_generate_one_string_cpu():
    from MetaGPT import MetaGPTTokenizer
    from train import check_validity
    from inference import broadband_target, generate_text, load_finetuned
    torch.manual_seed(0)
    np.random.seed(0)
    vocab = torch.load(C.VOCAB, weights_only=False)
    tok = MetaGPTTokenizer(vocab)
    model = load_finetuned(C.CHECKPOINTS / "finetuned_baseline" / "finetuned_model.pt", device="cpu")
    start = torch.tensor([tok.encode("<start>")])
    with torch.no_grad():
        text = generate_text(model, start, broadband_target().float(), tok, 70, vocab, device="cpu")
    assert text.startswith("<start>")
    print("generated:", text, "| valid:", check_validity(text, vocab, {v: k for k, v in vocab.items()}, tok))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
