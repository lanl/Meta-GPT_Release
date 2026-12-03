"""Held-out combination test: generate designs with the hold-out Meta-GPT and build Lumerical .fsp files.

Model: checkpoints/holdout_au_cross/finetuned_state_dict.pt (train_metagpt_holdout.py), which never
saw an Au top layer together with a cross during pretraining or fine-tuning.

Three groups, each n_targets x n_samples designs (default 50 x 8 = 400):

  heldout_free       targets = spectra of 'composition_test' structures (Au top layer + cross),
                     unconstrained sampling
  ordinary_free      targets = spectra of ordinary 'test' structures, unconstrained sampling
                     (reference group)
  heldout_au_prompt  the same targets as heldout_free, with the patterned-layer metal token
                     forced to Au; every other token is sampled by the model

Targets are drawn at random (fixed seed) from structures whose 50-point spectrum lies in [0, 1].
Neither split was used for training or checkpoint selection. The two target groups are different
structures and are not spectrally matched.

Sampling follows the generation cell of 'Finetuning Absorber Only.ipynb': one token at a time
from the full softmax, at most 70 new tokens, resampling until the string is valid. A string is
accepted when the notebook's check_validity passes and it also parses under the strict grammar
check of prepare_benchmark.py. Every attempt, including rejected ones, is recorded.

Stages:
  generate  sample the strings (no Lumerical needed). Skipped for a group that already has
            METASTRINGS.pt unless --regenerate is given.
  build     open Lumerical through lumapi, build each geometry with the original
            Metamolecule.create_GPT_geometry_no_run and scripts/lumerical/master script.lsf, save
            Absorber_<i>.fsp. Geometry is only built and saved. NO SIMULATION IS RUN.

Gold model (--au-material): the labelled dataset was simulated with 'Au (Gold) - Palik'
(scripts/Generate Metasurface.ipynb), whereas EvalMetasurface.py currently builds gold as
'Au (Gold) - Johnson and Christy'. Because the targets here are dataset spectra of gold
structures, the default 'palik' substitutes the dataset's gold model while the builder is loaded
(EvalMetasurface.py itself is not edited). Use --au-material johnson-christy to build exactly as
EvalMetasurface.py does. The choice is written to every manifest.

Usage (PyTorch conda environment; the build stage needs the Lumerical licence):
  python -u generate_holdout_fsp.py --stage generate
  python -u generate_holdout_fsp.py --stage build --limit 1     # smoke test: one .fsp per group
  python -u generate_holdout_fsp.py --stage build               # the rest (existing files are kept)

Outputs: MetaGPT_Holdout_AuCross/FDTD/<group>/
  METASTRINGS.pt / .csv     entry i is the structure in Absorber_<i>.fsp, with its target
  attempts.csv              every sampled string, accepted or rejected
  targets.npz               target dataset indices, 50-point target spectra, wavelengths
  generation_summary.json   validity and composition counts
  run_GC_nes_<group>.txt    SLURM array script (copy of the existing one; array range and folder changed)
  build_report.json         after the build stage
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, ast, csv, json, re, sys

import numpy as np
import torch

import train_metagpt_holdout as T          # model definition, tokenised labelled data, hold-out rule
import generate_mixed_broadband_fsp as G   # load_material (AlN), default lumapi path

P = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
ROOT = C.REPO_ROOT
NOTEBOOKS = C.SRC_METAGPT
MODEL_DIR = C.CHECKPOINTS / 'holdout_au_cross'           # released hold-out model
OUT = C.OUTPUTS / 'MetaGPT_Holdout_AuCross' / 'FDTD'
SLURM_TEMPLATE = C.REPO_ROOT / 'scripts' / 'slurm' / 'run_lumerical_array_mixed_parallel.slurm'  # not distributed; supply your own
CLUSTER_ROOT = '<CLUSTER_WORKDIR>/'                     # set to your cluster working folder
GROUPS = {'heldout_free': ('composition_test', False),
          'ordinary_free': ('test', False),
          'heldout_au_prompt': ('composition_test', True)}
SEED = 20261129
MAX_NEW_TOKENS = 70
MAX_ATTEMPTS = 50
GOLD = {'palik': 'Au (Gold) - Palik', 'johnson-christy': 'Au (Gold) - Johnson and Christy'}


def original_definitions(au_material):
    """check_validity and the geometry builder from the original modules. The files are not edited;
    for --au-material palik the gold material name is substituted in the loaded source only."""
    ns = {'re': re, 'np': np, 'defaultdict': defaultdict}
    wanted = [('train.py', {'parse_geometry_string_v2', 'check_validity'}),
              ('EvalMetasurface.py', {'parse_geometry_string_v2', 'Metamolecule'})]
    for filename, names in wanted:
        file = NOTEBOOKS / filename
        text = file.read_text(encoding='utf8')
        if filename == 'EvalMetasurface.py':
            current = '"Au (Gold) - Johnson and Christy"'
            active = [l for l in text.splitlines() if current in l and not l.strip().startswith('#')]
            if len(active) != 4:
                raise RuntimeError(f'EvalMetasurface.py: expected 4 active gold assignments, found {len(active)}')
            text = '\n'.join(l.replace(current, f'"{GOLD[au_material]}"') if not l.strip().startswith('#') else l
                             for l in text.splitlines())
        tree = ast.parse(text)
        body = [x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names]
        if {x.name for x in body} != names:
            raise RuntimeError(f'{filename}: expected definitions {sorted(names)}')
        exec(compile(ast.Module(body=body, type_ignores=[]), str(file), 'exec'), ns)
    return ns


def slurm_script(group, n):
    raw = SLURM_TEMPLATE.read_bytes()
    old_array, old_dir = b'#SBATCH --array=0-99%4', b'Mixed_Parallel_18k_Broadband_0p9/'
    if raw.count(old_array) != 1 or raw.count(old_dir) != 1:
        raise RuntimeError('SLURM template does not have the expected array line and folder')
    return raw.replace(old_array, f'#SBATCH --array=0-{n - 1}%4'.encode()).replace(old_dir, f'HoldoutAuCross_{group}/'.encode())


# --------------------------------------------------------------------------
# Stage 1: generation
# --------------------------------------------------------------------------
def generate(a):
    from MetaGPT import MetaGPTTokenizer
    vocab = torch.load(T.CORPUS / 'vocab.pt', map_location='cpu', weights_only=False)
    reverse = {i: s for s, i in vocab.items()}
    tokenizer = MetaGPTTokenizer(vocab)
    labelled, split, strings = T.load_labelled(vocab, tokenizer)
    ns = original_definitions(a.au_material)
    parse, _ = T.benchmark_functions()
    cross_ids = {i for s, i in vocab.items() if s.startswith('X.')}

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    saved = torch.load(MODEL_DIR / 'finetuned_state_dict.pt', map_location=device, weights_only=False)
    model = T.build_model(vocab, device)
    model.load_state_dict(saved['model'])
    model.eval()

    spectra = torch.load(C.DATA / 'master_absorption.pt', map_location='cpu', weights_only=False)[:, ::16].float()
    wavelength = np.asarray(torch.load(C.DATA / 'master_wavelength.pt', weights_only=False), dtype=np.float64)[::16]
    bounded = ((spectra >= 0) & (spectra <= 1)).all(dim=1)
    training_strings = {strings[i].replace('Si3N4', 'SiN') for i, s in enumerate(split) if s == 'train'}

    # One fixed target list per split, shared by the groups that use that split.
    targets = {}
    for name in ('composition_test', 'test'):
        pool = [i for i, s in enumerate(split) if s == name and bool(bounded[i])]
        g = torch.Generator().manual_seed(SEED + (0 if name == 'test' else 1))
        targets[name] = [pool[k] for k in torch.randperm(len(pool), generator=g)[:a.targets].tolist()]

    def sample(spectrum, gen, force_au):
        seq = [vocab['<start>']]
        for _ in range(MAX_NEW_TOKENS):
            if force_au and len(seq) == T.TOP_METAL:
                nxt = vocab['Au']
            else:
                x = torch.tensor([seq], device=device)
                with torch.no_grad():
                    logits = model(x, spectrum.to(device).expand(1, len(seq), -1))[0, -1]
                nxt = int(torch.multinomial(torch.softmax(logits.double(), dim=-1).cpu(), 1, generator=gen))
            seq.append(nxt)
            if nxt == vocab['<end>']:
                break
        return ''.join(reverse[t] for t in seq)

    def valid(s):
        if not (s.startswith('<start>') and s.endswith('<end>')):
            return False
        if not ns['check_validity'](s, vocab, reverse, tokenizer):      # the notebook's acceptance rule
            return False
        try:
            parse(s)                                                     # strict grammar and lattice-size check
        except Exception:
            return False
        return True

    for gi, (group, (target_split, force_au)) in enumerate(GROUPS.items()):
        if group not in a.groups:
            continue
        out = OUT / group
        if (out / 'METASTRINGS.pt').exists() and not a.regenerate:
            print(f'{group}: keeping existing METASTRINGS.pt (use --regenerate to resample)', flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        gen = torch.Generator().manual_seed(SEED + 100 * (gi + 1))
        accepted, attempts = [], []
        for t, idx in enumerate(targets[target_split]):
            for j in range(a.samples):
                for k in range(1, MAX_ATTEMPTS + 1):
                    s = sample(spectra[idx], gen, force_au)
                    ok = valid(s)
                    attempts.append({'target_dataset_index': idx, 'sample': j, 'attempt': k, 'valid': int(ok), 'string': s})
                    if ok:
                        break
                else:
                    raise RuntimeError(f'{group}: no valid string in {MAX_ATTEMPTS} attempts for target {idx}')
                ids = tokenizer.encode(s)
                au_top = ids[T.TOP_METAL] == vocab['Au']
                cross = any(i in cross_ids for i in ids)
                accepted.append({'index': len(accepted), 'fsp_file': f'Absorber_{len(accepted)}.fsp',
                                 'target_dataset_index': idx, 'target_metastring': strings[idx], 'sample': j,
                                 'attempts': k, 'au_top': int(au_top), 'has_cross': int(cross),
                                 'au_top_and_cross': int(au_top and cross),
                                 'equals_target': int(s == strings[idx].replace('Si3N4', 'SiN')),
                                 'in_training_set': int(s in training_strings), 'metastring': s})
            print(f'{group}: target {t + 1}/{len(targets[target_split])}', flush=True)

        n = len(accepted)
        torch.save([r['metastring'] for r in accepted], out / 'METASTRINGS.pt')   # same format as the notebook
        for name, rows in (('METASTRINGS.csv', accepted), ('attempts.csv', attempts)):
            with (out / name).open('w', encoding='utf8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        np.savez(out / 'targets.npz', target_dataset_index=np.array(targets[target_split]),
                 target_spectrum=spectra[targets[target_split]].numpy(), wavelength_nm=wavelength,
                 design_target_dataset_index=np.array([r['target_dataset_index'] for r in accepted]))
        if SLURM_TEMPLATE.exists():   # cluster job script only if you provide a SLURM template
            (out / f'run_GC_nes_{group}.txt').write_bytes(slurm_script(group, n))
        first = [r for r in attempts if r['attempt'] == 1]
        summary = {'group': group, 'target_split': target_split, 'patterned_metal_forced_to_Au': force_au,
                   'checkpoint': 'MetaGPT_Holdout_AuCross/finetuned_state_dict.pt',
                   'checkpoint_best_epoch': saved.get('best_epoch'), 'targets': len(targets[target_split]),
                   'samples_per_target': a.samples, 'designs': n, 'seed': SEED,
                   'attempts_total': len(attempts), 'first_attempt_valid': sum(r['valid'] for r in first),
                   'first_attempt_valid_fraction': sum(r['valid'] for r in first) / len(first),
                   'unique_designs': len({r['metastring'] for r in accepted}),
                   'au_top': sum(r['au_top'] for r in accepted), 'has_cross': sum(r['has_cross'] for r in accepted),
                   'au_top_and_cross': sum(r['au_top_and_cross'] for r in accepted),
                   'targets_with_any_au_top_and_cross': len({r['target_dataset_index'] for r in accepted if r['au_top_and_cross']}),
                   'equals_target': sum(r['equals_target'] for r in accepted),
                   'in_training_set': sum(r['in_training_set'] for r in accepted),
                   'top_metals': dict(Counter(tokenizer.int_to_str[tokenizer.encode(r['metastring'])[T.TOP_METAL]] for r in accepted)),
                   'gold_material_for_build': GOLD[a.au_material],
                   'cluster_folder': CLUSTER_ROOT + f'HoldoutAuCross_{group}/',
                   'scope': 'Structures only. No FDTD simulation has been run.',
                   'limitations': ['Single model seed and single sampling seed.',
                                   'Samples for one target share a target and are not independent.',
                                   'Held-out and ordinary targets are different structures, not spectrally matched.',
                                   'Validity here is syntactic and lattice consistency, not fabrication feasibility.']}
        (out / 'generation_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
        print(json.dumps(summary, indent=2), flush=True)


# --------------------------------------------------------------------------
# Stage 2: build .fsp files (no simulation)
# --------------------------------------------------------------------------
def build(a):
    from MetaGPT import MetaGPTTokenizer
    vocab = torch.load(T.CORPUS / 'vocab.pt', map_location='cpu', weights_only=False)
    tokenizer = MetaGPTTokenizer(vocab)
    ns = original_definitions(a.au_material)
    todo = {}
    for group in a.groups:
        out = OUT / group
        if not (out / 'METASTRINGS.pt').exists():
            raise SystemExit(f'{out / "METASTRINGS.pt"} not found. Run --stage generate first.')
        recorded = json.loads((out / 'generation_summary.json').read_text(encoding='utf8'))['gold_material_for_build']
        if recorded != GOLD[a.au_material]:
            raise SystemExit(f'{group} was generated for {recorded!r}; rerun with the matching --au-material.')
        strings = torch.load(out / 'METASTRINGS.pt', weights_only=False)
        todo[group] = strings[:a.limit] if a.limit is not None else strings

    sys.path.append(a.lumapi)
    import lumapi
    fdtd = lumapi.FDTD(hide=a.hide)
    try:
        fdtd.eval(C.LSF.read_text())
        G.load_material(fdtd)                                   # AlN sampled data, as in the notebook
        builder = ns['Metamolecule'](vocab, tokenizer, fdtd)
        for group, strings in todo.items():
            out = OUT / group
            built = 0
            for i, s in enumerate(strings):
                target_file = out / f'Absorber_{i}.fsp'
                if target_file.exists() and target_file.stat().st_size > 0 and not a.overwrite:
                    continue
                # Builds geometry, source, FDTD region and monitor, then saves. It never runs.
                builder.create_GPT_geometry_no_run(s, str(out), i)
                fdtd.switchtolayout()
                built += 1
                print(f'{group} [{i + 1}/{len(strings)}] {target_file.name}  {s}', flush=True)
            missing = [i for i in range(len(strings)) if not (out / f'Absorber_{i}.fsp').exists()
                       or (out / f'Absorber_{i}.fsp').stat().st_size == 0]
            report = {'group': group, 'requested': len(strings), 'built_this_run': built, 'missing_or_empty': missing,
                      'gold_material': GOLD[a.au_material], 'folder': str(out),
                      'scope': 'Geometry built and saved only. No simulation was run.'}
            (out / 'build_report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
            print(json.dumps(report, indent=2), flush=True)
    finally:
        fdtd.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=['generate', 'build', 'all'], default='all')
    ap.add_argument('--groups', nargs='+', choices=list(GROUPS), default=list(GROUPS))
    ap.add_argument('--targets', type=int, default=50, help='targets per group')
    ap.add_argument('--samples', type=int, default=8, help='designs per target')
    ap.add_argument('--au-material', choices=list(GOLD), default='palik',
                    help="gold model for the build: 'palik' matches the labelled dataset (default); "
                         "'johnson-christy' is what EvalMetasurface.py currently uses")
    ap.add_argument('--regenerate', action='store_true', help='resample groups that already have METASTRINGS.pt')
    ap.add_argument('--lumapi', default=G.DEFAULT_LUMAPI, help='folder containing lumapi.py')
    ap.add_argument('--hide', action='store_true', help='do not show the Lumerical window')
    ap.add_argument('--limit', type=int, default=None, help='build only the first K structures of each group (smoke test)')
    ap.add_argument('--overwrite', action='store_true', help='rebuild .fsp files that already exist')
    a = ap.parse_args()
    if a.stage in ('generate', 'all'):
        generate(a)
    if a.stage in ('build', 'all'):
        build(a)
