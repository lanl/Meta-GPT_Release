"""Retrain the mixed parallel parameter-list baseline on the ORIGINAL Meta-GPT split.

The earlier checkpoint (mixed_parallel_seed42.pt) was trained on the revision
benchmark split (14,358 training structures, Au-top/cross structures held out).
This script trains the identical model on all 20,000 labeled structures with the
split and optimizer settings of ``Finetuning Absorber Only.ipynb``:

  split          torch.manual_seed(42); random_split(dataset, [18000, 2000])
  optimizer      AdamW, lr 3e-4, weight decay 0.1
  schedule       90 epochs, batch size 32, shuffled training batches
  checkpointing  keep the epoch with the lowest mean validation loss
  spectra        master_absorption.pt[:, ::16]  (50 points)

Not matched to Meta-GPT: this model has no structural pretraining (it is trained
from scratch) and its loss (categorical cross entropy + squared error on
normalized numeric fields) is not comparable to autoregressive token loss.

Usage:
  python retrain_mixed_original_split.py            # full run; resumes if interrupted
  python retrain_mixed_original_split.py --restart  # ignore any partial run

Outputs (this folder):
  mixed_parallel_original_split_seed42.pt            best checkpoint
  mixed_parallel_original_split_seed42_last.pt       resume state
  mixed_parallel_original_split_training_seed42.json loss history and settings
  mixed_parallel_original_split_indices.pt           train / validation dataset indices
"""
from pathlib import Path
import argparse, json, random, time

import torch

import mixed_parameter_transformer as mixed   # Model and compute_loss, unchanged
import parallel_transformer_experiment as base  # parameter encoding and spectra, unchanged

P = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
SEED = 42
N_TRAIN, N_VAL = 18000, 2000
LR, WEIGHT_DECAY, EPOCHS, BATCH = 3e-4, 0.1, 90, 32


def original_split():
    """Same call sequence as the notebook: seed 42, then random_split 18000/2000."""
    torch.manual_seed(42)
    train_set, val_set = torch.utils.data.random_split(range(N_TRAIN + N_VAL), [N_TRAIN, N_VAL])
    return list(train_set.indices), list(val_set.indices)


def encode_all():
    n = N_TRAIN + N_VAL
    if len(base.rows) != n:
        raise RuntimeError(f'expected {n} labeled structures, found {len(base.rows)}')
    glob = torch.zeros(n, 8, dtype=torch.long)
    cells = torch.zeros(n, 16, 3, dtype=torch.long)
    seen = set()
    for r in base.rows:
        i = int(r['dataset_index_zero_based'])
        glob[i], cells[i] = base.encode(r)
        seen.add(i)
    if len(seen) != n:
        raise RuntimeError('dataset indices are not unique')
    return base.spectra.clone(), glob, cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--restart', action='store_true', help='ignore a partial run and start from epoch 1')
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--smoke', type=int, default=None, help='testing only: use this many training examples')
    ap.add_argument('--tag', default='mixed_parallel_original_split', help='output file prefix')
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    C.OUTPUTS.mkdir(exist_ok=True)
    best_file = C.OUTPUTS / f'{a.tag}_seed{SEED}.pt'
    last_file = C.OUTPUTS / f'{a.tag}_seed{SEED}_last.pt'
    log_file = C.OUTPUTS / f'{a.tag}_training_seed{SEED}.json'

    train_idx, val_idx = original_split()
    if a.smoke:
        train_idx, val_idx = train_idx[:a.smoke], val_idx[:max(a.smoke // 4, BATCH)]
    else:
        torch.save({'train': train_idx, 'validation': val_idx,
                    'procedure': 'torch.manual_seed(42); torch.utils.data.random_split(range(20000), [18000, 2000])'},
                   C.OUTPUTS / f'{a.tag}_indices.pt')
    spectra, glob, cells = (t.to(device) for t in encode_all())
    train_t = torch.tensor(train_idx, device=device)
    val_t = torch.tensor(val_idx, device=device)

    torch.manual_seed(SEED)
    random.seed(SEED)
    model = mixed.Model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history, best, best_epoch, start_epoch, elapsed = [], float('inf'), 0, 0, 0.0
    if last_file.exists() and not a.restart:
        state = torch.load(last_file, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        history, best, best_epoch, start_epoch, elapsed = state['history'], state['best'], state['best_epoch'], state['epoch'], state['elapsed']
        print(f'Resuming after epoch {start_epoch}', flush=True)

    def run_epoch(idx, training):
        model.train(training)
        order = idx[torch.randperm(len(idx)).to(device)] if training else idx
        total, count = 0.0, 0
        for k in range(0, len(order), BATCH):
            b = order[k:k + BATCH]
            with torch.set_grad_enabled(training):
                loss, n = mixed.compute_loss(model(spectra[b]), glob[b], cells[b])
                if training:
                    opt.zero_grad(set_to_none=True)
                    (loss / n).backward()
                    opt.step()
            total += loss.item()
            count += n
        return total / count

    for epoch in range(start_epoch, a.epochs):
        t0 = time.time()
        tr = run_epoch(train_t, True)
        val = run_epoch(val_t, False)
        elapsed += time.time() - t0
        history.append({'epoch': epoch + 1, 'train': tr, 'validation': val})
        if val < best:
            best, best_epoch = val, epoch + 1
            torch.save({'model': model.state_dict(), 'best_epoch': best_epoch, 'seed': SEED,
                        'split': 'original 18000/2000 random split (seed 42)', 'validation_loss': best}, best_file)
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'rng': torch.get_rng_state(),
                    'history': history, 'best': best, 'best_epoch': best_epoch, 'epoch': epoch + 1, 'elapsed': elapsed}, last_file)
        log_file.write_text(json.dumps({
            'history': history, 'best': best, 'best_epoch': best_epoch,
            'parameter_count': sum(p.numel() for p in model.parameters()),
            'elapsed_seconds': elapsed, 'device': device,
            'training_examples': len(train_idx), 'validation_examples': len(val_idx),
            'split': 'torch.manual_seed(42); random_split(range(20000), [18000, 2000]), as in Finetuning Absorber Only.ipynb',
            'optimizer': f'AdamW lr {LR} weight decay {WEIGHT_DECAY}', 'epochs': a.epochs, 'batch_size': BATCH,
            'loss': 'sum categorical cross entropy plus squared error on normalized numeric fields, divided by active field count',
            'architecture': '12 blocks, 12 attention heads of dimension 55; 5-dimensional learned slot plus 50 spectral features, bidirectional attention',
            'initialization': 'from scratch; no structural pretraining',
            'limitations': ['Single seed.', 'No structural pretraining, unlike Meta-GPT.',
                            'Loss scale is not comparable to autoregressive token loss.', 'No FDTD evaluation.'],
        }, indent=2), encoding='utf8')
        print(f'epoch {epoch + 1}/{a.epochs}  train {tr:.6f}  validation {val:.6f}  best {best:.6f} (epoch {best_epoch})  {elapsed / 60:.1f} min', flush=True)
    print(f'Done. Best checkpoint: {best_file.name} (epoch {best_epoch}, validation {best:.6f})')


if __name__ == '__main__':
    main()
