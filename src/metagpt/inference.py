"""Minimal inference helpers for the quick start and tests (no Lumerical needed).

`generate_text` is the sampling loop used in the paper's generation notebooks
(e.g. notebooks/workflows/target_spectra/*.ipynb), copied unchanged except that it takes
`vocab` as an argument and defaults to CPU. `smooth_dct_truncate` and `broadband_target` reproduce
the broadband-absorber target defined in the figure notebooks.
"""
import numpy as np
import torch
from scipy.fftpack import dct, idct


def smooth_dct_truncate(spectrum, keep_k=10):
    coeffs = dct(spectrum, norm='ortho')
    coeffs[keep_k:] = 0
    return idct(coeffs, norm='ortho')


def broadband_target():
    """50-point broadband absorber target on master_wavelength[::16] (400-2559 nm)."""
    chosen_spectrum = torch.zeros(50)
    chosen_spectrum[:] = 0.9
    chosen_spectrum[0:5] = 0.5
    chosen_spectrum[45:50] = 0.5
    return torch.from_numpy(smooth_dct_truncate(chosen_spectrum.numpy()))


def generate_text(model, sample_text, spectrum, tokenizer, context_size, vocab, device='cpu'):
    for i in range(context_size):
        spectrum_temp = spectrum.expand(sample_text.size(1), sample_text.size(0), 50)
        spectrum_temp = spectrum_temp.transpose(0, 1)
        logits = model(sample_text.to(device), spectrum_temp.to(device))
        logits = logits.to(device)
        next_token_logits = logits[0, -1, :]
        top_logits, _ = torch.topk(logits[0, -1, :], k=len(vocab))
        new_logits = torch.where(
            condition=next_token_logits < top_logits[-1],
            input=torch.tensor(float("-inf"), device=device),
            other=next_token_logits
        )
        probabilities = torch.nn.functional.softmax(new_logits, dim=-1)
        next_token = np.random.choice(np.arange(len(vocab)), p=probabilities.detach().cpu().numpy())
        sample_text = torch.cat((sample_text, torch.tensor([next_token]).view(1, -1)), dim=-1)
        if next_token == vocab["<end>"]:
            break

    final_text = tokenizer.decode(sample_text[0])
    return final_text


def load_finetuned(path, device='cpu'):
    """Load a whole-model checkpoint (finetuned_model.pt). Requires src/metagpt on sys.path
    because the file unpickles classes from the module named `MetaGPT`."""
    model = torch.load(path, map_location=device, weights_only=False)
    model.eval()
    return model
