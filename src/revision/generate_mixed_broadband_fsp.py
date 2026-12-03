"""Mixed parallel parameter-list baseline -> broadband-absorber candidates -> Lumerical .fsp files.

Two stages, mirroring the generation cell of
``notebooks/workflows/Finetuning Absorber Only.ipynb``:

  generate  Sample N parameter lists from the mixed one-hot/continuous parallel
            transformer (``mixed_parallel_original_split_seed42.pt``, trained on the
            original 18,000/2,000 split) for the smoothed 0.9
            broadband-absorber target, and save METASTRINGS.pt / parameters.pt.
            No Lumerical needed. Skipped if METASTRINGS.pt already exists
            (use --regenerate to overwrite).
  build     Open Lumerical through lumapi, build each geometry with the
            unchanged original ``Metamolecule.create_GPT_geometry_no_run`` and
            ``scripts/lumerical/master script.lsf``, and save Absorber_<i>.fsp.
            Geometry is only built and saved. NO SIMULATION IS RUN.

Usage (from the PyTorch conda environment, with the Lumerical license reachable):

  python generate_mixed_broadband_fsp.py --limit 1   # generate 100 lists, build one .fsp as a smoke test
  python generate_mixed_broadband_fsp.py             # build the rest (existing files are kept)

Sampling semantics (same as ``mixed_parameter_transformer.generate``):
categorical heads (materials, rows, columns, per-cell shape) are sampled
independently from their softmax; continuous heads (thicknesses, period, cell
dimensions) are deterministic regressions snapped to the dataset grid. For a
single target spectrum the continuous values are therefore identical in every
sample; only the categorical choices vary.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, ast, csv, json, os, re, sys

import numpy as np
import torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
ROOT = C.REPO_ROOT
NOTEBOOKS = C.SRC_METAGPT
VOCAB = C.VOCAB
# Retrained on the original 18,000/2,000 split by retrain_mixed_original_split.py.
CHECKPOINT = C.CHECKPOINTS / 'mixed_parameter' / 'mixed_parallel_original_split_seed42.pt'
DEFAULT_OUT = C.OUTPUTS / 'Mixed_Parallel_18k_Broadband_0p9'
DEFAULT_LUMAPI = str(C.LUMAPI)


# --------------------------------------------------------------------------
# Original, unchanged definitions (tokenizer, validity check, geometry builder)
# --------------------------------------------------------------------------
def original_definitions():
    """Execute selected definitions from the original modules without importing
    their unrelated Lightning / Lumerical dependencies. The source is not edited."""
    ns = {'re': re, 'np': np, 'defaultdict': defaultdict}
    wanted = [('MetaGPT.py', {'build_trie', 'MetaGPTTokenizer'}),
              ('train.py', {'parse_geometry_string_v2', 'check_validity'}),
              ('EvalMetasurface.py', {'parse_geometry_string_v2', 'Metamolecule'})]
    for filename, names in wanted:
        file = NOTEBOOKS / filename
        tree = ast.parse(file.read_text(encoding='utf8'))
        body = [x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names]
        if {x.name for x in body} != names:
            raise RuntimeError(f'{filename}: expected definitions {sorted(names)}')
        exec(compile(ast.Module(body=body, type_ignores=[]), str(file), 'exec'), ns)
    return ns


def broadband_target():
    """Exactly the target of the notebook (cell 'smooth_dct_truncate'): a 0.9
    plateau with 0.5 edges on the 50-point grid, keeping 10 DCT coefficients."""
    from scipy.fftpack import dct, idct
    chosen = torch.zeros(50)
    chosen[:] = 0.9
    chosen[0:5] = 0.5
    chosen[45:50] = 0.5
    coeffs = dct(chosen.numpy(), norm='ortho')
    coeffs[10:] = 0
    return torch.from_numpy(idct(coeffs, norm='ortho')).float()


# --------------------------------------------------------------------------
# Stage 1: generation
# --------------------------------------------------------------------------
def generate(out, n, seed, checkpoint):
    import mixed_parameter_transformer as mixed  # also loads the benchmark tables
    import parallel_transformer_experiment as base

    ns = original_definitions()
    vocab = torch.load(VOCAB, map_location='cpu', weights_only=False)
    tokenizer = ns['MetaGPTTokenizer'](vocab)
    reversed_vocab = {v: k for k, v in vocab.items()}
    validate = mixed.validate_extracted()

    # CPU on purpose: the model is small and CPU sampling is reproducible.
    model = mixed.Model().to('cpu')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'])
    model.eval()

    target = broadband_target()
    torch.manual_seed(seed)
    strings, raw_strings, params, sampled_cat, sampled_shape = [], [], [], [], []
    attempts = 0
    with torch.no_grad():
        cats, nums, shape, dim = model(target.unsqueeze(0))
        cat_probs = [torch.softmax(z[0], dim=-1) for z in cats]
        shape_probs = torch.softmax(shape[0], dim=-1)            # (16, 6)
        numeric = nums[0]                                        # (3,)  in [0, 1]
        cell_dim = dim[0]                                        # (16, 2) in [0, 1]
        while len(strings) < n:
            attempts += 1
            c = [int(torch.multinomial(p, 1)) for p in cat_probs]
            sh = torch.multinomial(shape_probs, 1).squeeze(-1)
            raw = mixed.decode((c, numeric.tolist()), sh.numpy(), cell_dim.numpy())
            s = raw.replace('/Si3N4.', '/SiN.')                  # name used by the original tokenizer
            # Same acceptance rule as the notebook (check_validity), plus the revision range check.
            if not (validate(raw) and ns['check_validity'](s, vocab, reversed_vocab, tokenizer)):
                continue
            g = [0] * 8
            for j, i in enumerate(mixed.CAT_IDX):
                g[i] = c[j]
            for j, i in enumerate(mixed.NUM_IDX):
                g[i] = int(round(float(numeric[j]) * (len(base.categories[i]) - 1)))
            v = [base.categories[i][g[i]] for i in range(8)]
            rows, cols = int(v[5]), int(v[6])
            grid_idx = np.rint(cell_dim.numpy() * 16).astype(int)
            cells = []
            for a in range(rows):
                for b in range(cols):
                    k = a * 4 + b
                    name = base.shapes[int(sh[k])]
                    cells.append({'row': a, 'column': b, 'shape': name,
                                  'dimension_1_percent': None if name == 'EMPTY' else int(base.dims[grid_idx[k, 0]]),
                                  'dimension_2_percent': int(base.dims[grid_idx[k, 1]]) if name in ('L', 'X') else None})
            params.append({'index': len(strings), 'substrate': v[0], 'dielectric': v[1].replace('Si3N4', 'SiN'),
                           'dielectric_thickness_nm': int(v[2][:-2]), 'top_metal': v[3],
                           'top_metal_thickness_nm': int(v[4][:-2]), 'rows': rows, 'columns': cols,
                           'period_nm': int(v[7][:-2]), 'cells': cells})
            strings.append(s)
            raw_strings.append(raw)
            sampled_cat.append(c)
            sampled_shape.append(sh.tolist())

    out.mkdir(parents=True, exist_ok=True)
    wavelength = torch.as_tensor(np.asarray(torch.load(C.DATA / 'master_wavelength.pt', weights_only=False), dtype=np.float64))[::16]
    # METASTRINGS.pt has the same format as the notebook output: a list of strings,
    # where entry i is the structure in Absorber_<i>.fsp.
    torch.save(strings, out / 'METASTRINGS.pt')
    torch.save(target, out / 'chosen_spectrum.pt')
    torch.save({
        'description': 'Mixed parallel parameter-list baseline (one-hot categorical + continuous regression) '
                       'for the smoothed 0.9 broadband-absorber target. Entry i corresponds to Absorber_<i>.fsp.',
        'metastrings': strings,
        'raw_decoded_strings': raw_strings,
        'parameters': params,
        'target_spectrum': target,
        'target_wavelength_nm': wavelength,
        'model_outputs': {
            'categorical_fields': ['substrate', 'dielectric', 'top_metal', 'rows', 'columns'],
            'categorical_labels': [list(base.categories[i]) for i in mixed.CAT_IDX],
            'categorical_probabilities': cat_probs,
            'numeric_fields': ['dielectric_thickness', 'top_metal_thickness', 'period'],
            'numeric_normalized': numeric,
            'shape_labels': list(base.shapes),
            'shape_probabilities': shape_probs,
            'cell_dimension_normalized': cell_dim,
        },
        'sampled_categorical_indices': torch.tensor(sampled_cat),
        'sampled_shape_indices': torch.tensor(sampled_shape),
        'sampling': 'categorical heads sampled independently; continuous heads deterministic, snapped to the dataset grid',
        'seed': seed, 'attempts': attempts, 'checkpoint': checkpoint.name, 'checkpoint_best_epoch': int(saved['best_epoch']),
        'checkpoint_training_split': str(saved.get('split', 'revision benchmark split (14,358 training structures)')),
        'torch_version': str(torch.__version__),
    }, out / 'parameters.pt')
    with (out / 'METASTRINGS.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['index', 'fsp_file', 'metastring'])
        for i, s in enumerate(strings):
            w.writerow([i, f'Absorber_{i}.fsp', s])
    summary = {'checkpoint': checkpoint.name, 'generated': len(strings), 'attempts': attempts, 'unique': len(set(strings)), 'seed': seed,
               'top_metals': dict(Counter(p['top_metal'] for p in params)),
               'dielectrics': dict(Counter(p['dielectric'] for p in params)),
               'substrates': dict(Counter(p['substrate'] for p in params)),
               'lattices': dict(Counter(f"{p['rows']}x{p['columns']}" for p in params)),
               'continuous_values_shared_by_all_samples': {k: params[0][k] for k in ('dielectric_thickness_nm', 'top_metal_thickness_nm', 'period_nm')},
               'scope': 'Structures only. No FDTD simulation has been run.'}
    (out / 'generation_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print(json.dumps(summary, indent=2))


# --------------------------------------------------------------------------
# Stage 2: build .fsp files (no simulation)
# --------------------------------------------------------------------------
def load_material(fdtd):
    """AlN sampled-data material, as in the notebook."""
    data = np.loadtxt(str(C.MATERIALS / 'Pastrnak-o.csv'), delimiter=',')
    c = 299792458
    if fdtd.materialexists('AlN (Aluminum Nitride)') == 1:
        fdtd.deletematerial('AlN (Aluminum Nitride)')
    permittivity = np.zeros((data[:, 0].shape[0], 2), dtype='complex128')
    permittivity[:, 0] = c / (data[:, 0] * 10 ** -9)
    permittivity[:, 1] = data[:, 1] ** 2
    fdtd.setmaterial(fdtd.addmaterial('Sampled data'), 'name', 'AlN (Aluminum Nitride)')
    fdtd.setmaterial('AlN (Aluminum Nitride)', 'Anisotropy', 0)
    fdtd.setmaterial('AlN (Aluminum Nitride)', 'sampled data', permittivity)


def build(out, lumapi_path, hide, limit, overwrite, fdtd=None):
    strings = torch.load(out / 'METASTRINGS.pt', weights_only=False)
    if limit is not None:
        strings = strings[:limit]
    ns = original_definitions()
    vocab = torch.load(VOCAB, map_location='cpu', weights_only=False)
    tokenizer = ns['MetaGPTTokenizer'](vocab)
    own = fdtd is None
    if own:
        sys.path.append(lumapi_path)
        import lumapi
        fdtd = lumapi.FDTD(hide=hide)
    try:
        fdtd.eval(C.LSF.read_text())
        load_material(fdtd)
        builder = ns['Metamolecule'](vocab, tokenizer, fdtd)
        directory = str(out)
        built = 0
        for i, s in enumerate(strings):
            target_file = out / f'Absorber_{i}.fsp'
            if target_file.exists() and not overwrite:
                continue
            # Builds the geometry, sources, FDTD region and monitor, then saves. It never runs.
            builder.create_GPT_geometry_no_run(s, directory, i)
            fdtd.switchtolayout()
            built += 1
            print(f'[{i + 1}/{len(strings)}] {target_file.name}  {s}', flush=True)
    finally:
        if own:
            fdtd.close()
    missing = [i for i in range(len(strings)) if not (out / f'Absorber_{i}.fsp').exists() or (out / f'Absorber_{i}.fsp').stat().st_size == 0]
    report = {'requested': len(strings), 'built_this_run': built, 'missing_or_empty': missing, 'folder': str(out),
              'scope': 'Geometry built and saved only. No simulation was run.'}
    if own:
        (out / 'build_report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=['generate', 'build', 'all'], default='all')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=20261128)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--checkpoint', type=Path, default=CHECKPOINT, help='mixed-model checkpoint to sample from')
    ap.add_argument('--regenerate', action='store_true', help='overwrite existing METASTRINGS.pt / parameters.pt')
    ap.add_argument('--lumapi', default=DEFAULT_LUMAPI, help='folder containing lumapi.py')
    ap.add_argument('--hide', action='store_true', help='do not show the Lumerical window')
    ap.add_argument('--limit', type=int, default=None, help='build only the first K structures (smoke test)')
    ap.add_argument('--overwrite', action='store_true', help='rebuild .fsp files that already exist')
    a = ap.parse_args()
    out = a.out.resolve()
    if C.OUTPUTS not in out.parents:
        raise SystemExit('Output folder must be inside outputs/')
    if a.stage in ('generate', 'all'):
        if (out / 'METASTRINGS.pt').exists() and not a.regenerate:
            print(f'Keeping existing {out / "METASTRINGS.pt"} (use --regenerate to resample).')
        else:
            if not a.checkpoint.exists():
                raise SystemExit(f'Checkpoint not found: {a.checkpoint}. Run retrain_mixed_original_split.py first.')
            generate(out, a.n, a.seed, a.checkpoint.resolve())
    if a.stage in ('build', 'all'):
        build(out, a.lumapi, a.hide, a.limit, a.overwrite)
