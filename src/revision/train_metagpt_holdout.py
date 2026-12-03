"""Retrain Meta-GPT with one structural combination held out: Au top layer + cross (X) cell.

Purpose (composition / reuse): the released Meta-GPT checkpoints
saw Au-top structures that contain a cross during both pretraining and
fine-tuning, so they cannot be used to test a held-out combination. This script
repeats the original two-stage training with that combination removed from BOTH
stages. Au top layers (without a cross) and crosses (under other metals) remain.

Model and optimiser follow the original code (MetaGPT.MetaGPTv3 is imported
unchanged from src/metagpt):

  model      12 blocks, 12 heads, token embedding 5, spectral embedding 50,
             vocabulary 694, context 140
  pretrain   submit_training.py: next-token prediction with a zero spectrum,
             AdamW lr 3e-4, weight decay 0.1, 30 epochs, 80/20 split.
             Batch size 256 = the original 64 per GPU x 4 GPUs (DDP).
             Corpus: the released 1,000,000-string tensor MINUS every Au-top
             string with a cross, and MINUS strings equal (up to a periodic
             shift of the cell grid) to any labelled structure outside the
             training split.
  fine-tune  'Finetuning Absorber Only.ipynb': AdamW lr 3e-4, weight decay 0.1,
             90 epochs, batch 32, spectra master_absorption.pt[:, ::16], keep
             the epoch with the lowest mean validation loss.
             Data: benchmark_splits.csv 'train' (14,358) for training and
             'validation' (1,795) for checkpoint selection. The 'test',
             'composition_validation' and 'composition_test' rows are never read
             for training or model selection.

Differences from the released model that remain: single GPU instead of 4-GPU
DDP; smaller pretraining corpus and smaller fine-tuning set (the hold-out
removes data); one seed.

Usage (PyTorch conda environment, GPU):
  python -u train_metagpt_holdout.py                 # pretrain, then fine-tune; resumes if interrupted
  python -u train_metagpt_holdout.py --stage pretrain
  python -u train_metagpt_holdout.py --stage finetune
  python -u train_metagpt_holdout.py --restart       # ignore partial runs

Outputs (outputs/MetaGPT_Holdout_AuCross/; the released result is checkpoints/holdout_au_cross/):
  pretraining_filter.json          what was removed from the pretraining corpus
  pretraining_kept_indices.pt      rows of input_x.pt used for pretraining (train / validation)
  pretrain_checkpoint.ckpt         {'model': state_dict, ...} after the last pretraining epoch
  pretrain_log.json                pretraining loss history and settings
  finetuned_state_dict.pt          best fine-tuned weights (state_dict)
  finetuned_model.pt               same weights saved as a whole model, as the original notebooks expect
  finetune_log.json                fine-tuning loss history and settings
  *_last.pt                        resume states

No structure is generated and no FDTD simulation is run by this script.
"""
from pathlib import Path
import argparse, ast, csv, json, re, sys, time

import torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
ROOT = C.REPO_ROOT
NOTEBOOKS = C.SRC_METAGPT
CORPUS = C.PRETRAIN
SEED = 42
SEQ = 70                      # padded token length, as in the released tensors
HEADER = 22                   # tokens of '<start>stack|rows&cols.period|' (fixed length)
TOP_METAL = 10                # token position of the patterned-layer metal
MODEL = dict(num_blocks=12, number_of_heads=12, embedding_dim=5, spectral_dim=50, context_size=140)
LR, WEIGHT_DECAY = 3e-4, 0.1
PRE_EPOCHS, PRE_BATCH = 30, 256
FT_EPOCHS, FT_BATCH = 90, 32

sys.path.insert(0, str(NOTEBOOKS))


def benchmark_functions():
    """parse / group_key from prepare_benchmark.py, without running that script."""
    source = P / 'prepare_benchmark.py'
    tree = ast.parse(source.read_text(encoding='utf8'))
    body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in {'parse', 'group_key'}]
    ns = {'re': re}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), 'exec'), ns)
    return ns['parse'], ns['group_key']


def load_labelled(vocab, tokenizer):
    """Labelled structures as padded token rows, with their benchmark split."""
    rows = list(csv.DictReader((C.BENCHMARK / 'benchmark_splits.csv').open(encoding='utf8', newline='')))
    strings = [str(s) for s in torch.load(C.DATA / 'master_strings.pt', map_location='cpu', weights_only=False)]
    if len(rows) != len(strings):
        raise RuntimeError('benchmark_splits.csv and master_strings.pt disagree in length')
    tokens = torch.full((len(strings), SEQ), vocab['<pad>'], dtype=torch.long)
    split = [None] * len(strings)
    for r in rows:
        i = int(r['dataset_index_zero_based'])
        if r['metastring'] != strings[i]:
            raise RuntimeError(f'benchmark_splits.csv row {i} does not match master_strings.pt')
        ids = tokenizer.encode(strings[i].replace('Si3N4', 'SiN'))   # same renaming as the notebook
        tokens[i, :len(ids)] = torch.tensor(ids)
        split[i] = r['split']
    return tokens, split, strings


def au_cross_mask(tokens, vocab):
    """True for rows whose patterned layer is Au and that contain at least one cross cell."""
    cross_ids = torch.tensor(sorted(i for s, i in vocab.items() if s.startswith('X.')))
    if len(cross_ids) != 289:
        raise RuntimeError(f'expected 289 cross tokens, found {len(cross_ids)}')
    return (tokens[:, TOP_METAL] == vocab['Au']) & torch.isin(tokens, cross_ids).any(dim=1)


def header_hash(tokens):
    w = torch.arange(1, HEADER + 1, dtype=torch.long) * 1000003 + 12345
    return (tokens[:, :HEADER] * w).sum(dim=1)


def loss_fn(model, x, spectrum, pad):
    logits = model(x[:, :-1], spectrum)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten(), ignore_index=pad)


def run_epochs(model, opt, data, spectra, train_idx, val_idx, epochs, batch, pad, device, last_file, log_file,
               settings, restart, on_improve=None, on_epoch=None):
    """Shared loop. spectra=None means the zero spectrum used for pretraining."""
    history, best, best_epoch, start, elapsed = [], float('inf'), 0, 0, 0.0
    if last_file.exists() and not restart:
        state = torch.load(last_file, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        history, best, best_epoch, start, elapsed = state['history'], state['best'], state['best_epoch'], state['epoch'], state['elapsed']
        print(f'Resuming after epoch {start}', flush=True)

    def spec(b, t):
        if spectra is None:
            return torch.zeros(len(b), t, MODEL['spectral_dim'], device=device)
        return spectra[b].unsqueeze(1).expand(-1, t, -1)

    def epoch(idx, training):
        model.train(training)
        order = idx[torch.randperm(len(idx)).to(device)] if training else idx
        size = batch if training else max(batch, 512)
        losses = []
        for k in range(0, len(order), size):
            b = order[k:k + size]
            x = data[b]
            with torch.set_grad_enabled(training):
                loss = loss_fn(model, x, spec(b, x.size(1) - 1), pad)
                if training:
                    loss.backward()
                    opt.step()
                    opt.zero_grad()
            losses.append(loss.detach())
        return torch.stack(losses).mean().item()       # mean of batch means, as in the original loops

    for e in range(start, epochs):
        t0 = time.time()
        tr = epoch(train_idx, True)
        val = epoch(val_idx, False)
        elapsed += time.time() - t0
        history.append({'epoch': e + 1, 'train': tr, 'validation': val})
        improved = val < best
        if improved:
            best, best_epoch = val, e + 1
            if on_improve:
                on_improve(model, best, best_epoch)
        if on_epoch:
            on_epoch(model, opt, e + 1)
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'rng': torch.get_rng_state(),
                    'history': history, 'best': best, 'best_epoch': best_epoch, 'epoch': e + 1, 'elapsed': elapsed}, last_file)
        log_file.write_text(json.dumps({**settings, 'history': history, 'best_validation': best, 'best_epoch': best_epoch,
                                        'epochs_completed': e + 1, 'elapsed_seconds': elapsed, 'device': device}, indent=2), encoding='utf8')
        print(f'epoch {e + 1}/{epochs}  train {tr:.5f}  validation {val:.5f}  best {best:.5f} (epoch {best_epoch})  '
              f'{elapsed / 60:.1f} min', flush=True)
    return best, best_epoch


def build_model(vocab, device):
    from MetaGPT import MetaGPTv3
    return MetaGPTv3(MODEL['num_blocks'], MODEL['number_of_heads'], MODEL['embedding_dim'], MODEL['spectral_dim'],
                     len(vocab), MODEL['context_size']).to(device)


# --------------------------------------------------------------------------
# Stage 1: structural pretraining without the held-out combination
# --------------------------------------------------------------------------
def filter_corpus(out, vocab, labelled, split, smoke):
    corpus = torch.load(CORPUS / 'input_x.pt', map_location='cpu', weights_only=False).long()
    if corpus.dim() != 2 or corpus.size(1) != SEQ:
        raise RuntimeError(f'unexpected pretraining tensor shape {tuple(corpus.shape)}')
    if smoke:
        corpus = corpus[:smoke]
    n = corpus.size(0)
    held = au_cross_mask(corpus, vocab)

    # Strings equal, up to a periodic shift of the cell grid, to a labelled structure outside 'train'.
    parse, group_key = benchmark_functions()
    reverse = {i: s for s, i in vocab.items()}
    end, pad = vocab['<end>'], vocab['<pad>']

    def text(row):
        ids = row.tolist()
        return ''.join(reverse[t] for t in ids[:ids.index(end) + 1])

    outside = torch.tensor([s != 'train' for s in split])
    keys = {group_key(text(r)) for r in labelled[outside]}
    candidates = (torch.isin(header_hash(corpus), header_hash(labelled[outside])) & ~held).nonzero().flatten()
    relative = torch.zeros(n, dtype=torch.bool)
    for i in candidates.tolist():
        if group_key(text(corpus[i])) in keys:
            relative[i] = True

    keep = (~held & ~relative).nonzero().flatten()
    if au_cross_mask(corpus[keep], vocab).any():
        raise RuntimeError('held-out combination survived the filter')
    g = torch.Generator().manual_seed(SEED)
    keep = keep[torch.randperm(len(keep), generator=g)]
    n_train = int(round(0.8 * len(keep)))
    torch.save({'train': keep[:n_train], 'validation': keep[n_train:]}, out / 'pretraining_kept_indices.pt')
    report = {'source': str(CORPUS / 'input_x.pt'), 'rows_read': n, 'removed_au_top_with_cross': int(held.sum()),
              'removed_relatives_of_non_training_labelled_structures': int(relative.sum()),
              'kept': len(keep), 'pretrain_train': n_train, 'pretrain_validation': len(keep) - n_train,
              'rule': 'token 10 (patterned-layer metal) == Au AND any cell token starts with "X."',
              'relatives': 'same stack, lattice and period, and cell grid equal up to a periodic shift (group_key in prepare_benchmark.py)',
              'not_checked': 'rotations, reflections and near-duplicates of ordinary validation/test structures. '
                             'Every Au-top structure with a cross is removed, so all symmetric relatives of the held-out combination are removed.'}
    (out / 'pretraining_filter.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2), flush=True)
    return corpus, keep[:n_train], keep[n_train:]


def pretrain(out, vocab, labelled, split, device, a):
    torch.manual_seed(SEED)
    corpus, train_idx, val_idx = filter_corpus(out, vocab, labelled, split, a.smoke)
    model = build_model(vocab, device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ckpt = out / 'pretrain_checkpoint.ckpt'

    def save_last_epoch(model, opt, epoch):          # the original keeps the last epoch
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'held_out': 'Au top layer + cross'}, ckpt)

    settings = {'stage': 'pretraining', 'optimizer': f'AdamW lr {LR} weight decay {WEIGHT_DECAY}', 'batch_size': a.pretrain_batch,
                'epochs': a.pretrain_epochs, 'training_strings': len(train_idx), 'validation_strings': len(val_idx),
                'spectrum': 'zeros', 'checkpoint': 'last epoch, as in submit_training.py', 'seed': SEED, 'model': MODEL}
    run_epochs(model, opt, corpus.to(device), None, train_idx.to(device), val_idx.to(device), a.pretrain_epochs, a.pretrain_batch,
               vocab['<pad>'], device, out / 'pretrain_last.pt', out / 'pretrain_log.json', settings, a.restart,
               on_epoch=save_last_epoch)
    print(f'Pretraining done: {ckpt.name}', flush=True)


# --------------------------------------------------------------------------
# Stage 2: supervised fine-tuning on the training split only
# --------------------------------------------------------------------------
def finetune(out, vocab, labelled, split, device, a):
    ckpt = out / 'pretrain_checkpoint.ckpt'
    if not ckpt.exists():
        raise SystemExit(f'{ckpt} not found. Run --stage pretrain first.')
    pre = torch.load(ckpt, map_location=device, weights_only=False)
    if pre['epoch'] != a.pretrain_epochs:
        raise SystemExit(f'Pretraining stopped at epoch {pre["epoch"]} of {a.pretrain_epochs}; finish it first.')
    spectra = torch.load(C.DATA / 'master_absorption.pt', map_location='cpu', weights_only=False)[:, ::16].float()
    train_idx = torch.tensor([i for i, s in enumerate(split) if s == 'train'])
    val_idx = torch.tensor([i for i, s in enumerate(split) if s == 'validation'])
    if a.smoke:
        train_idx, val_idx = train_idx[:a.smoke], val_idx[:max(a.smoke // 4, FT_BATCH)]

    torch.manual_seed(SEED)
    model = build_model(vocab, device)
    model.load_state_dict(pre['model'])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    def save_best(model, best, epoch):
        torch.save({'model': model.state_dict(), 'best_epoch': epoch, 'validation_loss': best, 'seed': SEED,
                    'held_out': 'Au top layer + cross', 'model_settings': MODEL}, out / 'finetuned_state_dict.pt')
        torch.save(model, out / 'finetuned_model.pt')     # whole model, as loaded by the original notebooks

    settings = {'stage': 'fine-tuning', 'optimizer': f'AdamW lr {LR} weight decay {WEIGHT_DECAY}', 'batch_size': FT_BATCH,
                'epochs': a.finetune_epochs, 'training_structures': len(train_idx), 'validation_structures': len(val_idx),
                'split': "benchmark_splits.csv: 'train' for training, 'validation' for checkpoint selection",
                'never_used': ['test', 'composition_validation', 'composition_test'],
                'spectrum': 'master_absorption.pt[:, ::16]', 'initialization': ckpt.name, 'seed': SEED, 'model': MODEL,
                'limitations': ['Single seed.', 'Loss is on ordinary validation structures only.', 'No generation or FDTD evaluation.']}
    best, best_epoch = run_epochs(model, opt, labelled.to(device), spectra.to(device), train_idx.to(device), val_idx.to(device),
                                  a.finetune_epochs, FT_BATCH, vocab['<pad>'], device, out / 'finetune_last.pt',
                                  out / 'finetune_log.json', settings, a.restart, on_improve=save_best)
    print(f'Fine-tuning done. Best checkpoint: finetuned_state_dict.pt (epoch {best_epoch}, validation {best:.5f})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=['pretrain', 'finetune', 'all'], default='all')
    ap.add_argument('--restart', action='store_true', help='ignore partial runs and start the selected stage(s) from epoch 1')
    ap.add_argument('--pretrain-epochs', type=int, default=PRE_EPOCHS)
    ap.add_argument('--finetune-epochs', type=int, default=FT_EPOCHS)
    ap.add_argument('--pretrain-batch', type=int, default=PRE_BATCH, help='lower only if the GPU runs out of memory; changes the comparison')
    ap.add_argument('--smoke', type=int, default=None, help='testing only: use this many rows; writes to a separate folder')
    ap.add_argument('--allow-cpu', action='store_true', help='testing only')
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu' and not a.allow_cpu:
        raise SystemExit('CUDA is not available. Refusing to train on CPU (use --allow-cpu only for a smoke test).')
    print('device:', device, torch.cuda.get_device_name(0) if device == 'cuda' else '', flush=True)
    out = C.OUTPUTS / ('MetaGPT_Holdout_AuCross_smoke' if a.smoke else 'MetaGPT_Holdout_AuCross')
    out.mkdir(exist_ok=True)

    from MetaGPT import MetaGPTTokenizer
    vocab = torch.load(CORPUS / 'vocab.pt', map_location='cpu', weights_only=False)
    labelled, split, _ = load_labelled(vocab, MetaGPTTokenizer(vocab))

    # The token rule must reproduce the benchmark hold-out exactly.
    flagged = au_cross_mask(labelled, vocab)
    expected = torch.tensor([s.startswith('composition') for s in split])
    if not torch.equal(flagged, expected):
        raise RuntimeError('token-level Au/cross rule does not match the composition split in benchmark_splits.csv')
    print(f'hold-out check passed: {int(flagged.sum())} labelled Au-top/cross structures, none in the training split', flush=True)

    if a.stage in ('pretrain', 'all'):
        pretrain(out, vocab, labelled, split, device, a)
    if a.stage in ('finetune', 'all'):
        finetune(out, vocab, labelled, split, device, a)
