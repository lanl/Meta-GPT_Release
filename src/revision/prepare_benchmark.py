"""Create reproducible dataset splits and a reversible parameter encoding.

Outputs are restricted to this revision directory. This is a preparation step;
no optical performance or model generalization is evaluated here.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import random
import re
import torch

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
SOURCE = C.DATA / 'master_strings.pt'
SEED = 20261103

def parse(text):
    text = text.removeprefix('<start>').removesuffix('<end>')
    stack, lattice, geometry = text.split('|')
    layers = [x.split('.', 1) for x in stack.split('/')]
    dims, period = lattice.split('.', 1)
    rows, cols = map(int, dims.split('&'))
    cells = [row.split('_') for row in geometry.split(';')]
    if len(layers) != 3 or len(cells) != rows or any(len(row) != cols for row in cells):
        raise ValueError('Malformed structure: ' + text)
    for row in cells:
        for cell in row:
            if not (cell == '()' or re.fullmatch(r'[CSHLX]\.\d+(?:\.\d+)?', cell)):
                raise ValueError('Malformed cell: ' + cell)
    return layers, rows, cols, period, cells

def parameter_tokens(text):
    layers, rows, cols, period, cells = parse(text)
    tokens = [x for pair in layers for x in pair] + [str(rows), str(cols), period]
    for row in cells:
        for cell in row:
            tokens.extend(['EMPTY', 'NA', 'NA'] if cell == '()' else (cell.split('.') + ['NA'] * (3 - len(cell.split('.')))))
    return tokens

def decode(tokens):
    layers = [tokens[i] + '.' + tokens[i+1] for i in (0, 2, 4)]
    rows, cols = int(tokens[6]), int(tokens[7])
    if len(tokens) != 9 + 3 * rows * cols:
        raise ValueError('Unexpected parameter length')
    cells = []
    for i in range(rows * cols):
        shape, a, b = tokens[9 + 3*i:12 + 3*i]
        cells.append('()' if shape == 'EMPTY' else '.'.join([shape, a] + ([] if b == 'NA' else [b])))
    return '<start>' + '/'.join(layers) + '|' + str(rows) + '&' + str(cols) + '.' + tokens[8] + '|' + ';'.join('_'.join(cells[r*cols:(r+1)*cols]) for r in range(rows)) + '<end>'

def group_key(text):
    # Periodic translations of the cell grid represent the same physical layout
    # with a shifted origin. Rotations/reflections are not collapsed here.
    layers, rows, cols, period, cells = parse(text)
    variants = [tuple(cells[(r+dr)%rows][(c+dc)%cols] for r in range(rows) for c in range(cols)) for dr in range(rows) for dc in range(cols)]
    return (tuple(tuple(x) for x in layers), rows, cols, period, min(variants))

strings = [str(x) for x in torch.load(SOURCE, map_location='cpu', weights_only=False)]
groups = defaultdict(list)
for idx, string in enumerate(strings):
    if decode(parameter_tokens(string)) != string:
        raise ValueError(f'round-trip mismatch at {idx}')
    groups[group_key(string)].append(idx)

rng = random.Random(SEED)
keys = list(groups)
rng.shuffle(keys)
ordinary = []
holdout = []
for key in keys:
    indices = groups[key]
    layers, _, _, _, cells = parse(strings[indices[0]])
    is_holdout = layers[2][0] == 'Au' and any(x.startswith('X.') for row in cells for x in row)
    (holdout if is_holdout else ordinary).append(indices)

# Allocate whole physical-equivalence groups. Each condition is randomized
# separately; no training includes any Au/cross example.
split = {}
for group_list, names in [(ordinary, ('train', 'validation', 'test')), (holdout, ('composition_validation', 'composition_test'))]:
    n = len(group_list)
    boundaries = (int(n*0.8), int(n*0.9)) if len(names) == 3 else (int(n*0.5),)
    for i, group in enumerate(group_list):
        name = names[sum(i >= b for b in boundaries)]
        for idx in group:
            split[idx] = name

with (C.BENCHMARK / 'benchmark_splits.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['dataset_index_zero_based', 'split', 'metastring', 'parameter_tokens_json'])
    for idx, string in enumerate(strings):
        writer.writerow([idx, split[idx], string, json.dumps(parameter_tokens(string), separators=(',', ':'))])

counts = Counter(split.values())
manifest = {'seed': SEED, 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(), 'split_counts': dict(counts), 'structures': len(strings), 'translation_equivalence_groups': len(groups), 'roundtrip_verified': len(strings), 'holdout': 'Au top layer and at least one X cell', 'limitations': ['Symmetry beyond periodic translations is not collapsed.', 'Pretraining corpus has not yet been filtered.', 'No guarantee existing targets are physically valid: absorption range audit is pending.', 'The proposed parameter encoding is variable length and uses three fields per cell; token vocabulary, sequence lengths, parameters, and compute must be compared explicitly.']}
(C.BENCHMARK / 'benchmark_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(json.dumps(manifest, indent=2))
