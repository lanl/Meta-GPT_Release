"""Pick a fixed-size FDTD subset of each hold-out group and write a matching SLURM array script.

The .fsp files built by generate_holdout_fsp.py are not touched. For each group in
MetaGPT_Holdout_AuCross/FDTD/<group>/ this keeps K designs per target (default 4 of 8, so
50 x 4 = 200 per group):

  1. every Au-top + cross design of that target (at most 4 per target in the current data), then
  2. the remaining samples of that target in sample order (0, 1, 2, ...).

So every design with the held-out combination is simulated, and every target gets the same
number of simulations. Because Au-top + cross designs are kept preferentially, the subset
over-represents them: report composition rates from generation_summary.json (all 400 designs),
not from the subset.

Writes, per group:
  fdtd_subset.csv                  chosen designs with the reason each was chosen
  run_GC_nes_<group>_subset.txt    the existing SLURM script with only the --array line changed
                                   to the chosen Absorber indices (same %4 concurrency)
  fdtd_subset_summary.json

Usage:  python -u select_holdout_fdtd_subset.py [--per-target 4]
"""
from pathlib import Path
import argparse, csv, json, re

P = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
OUT = C.OUTPUTS / 'MetaGPT_Holdout_AuCross' / 'FDTD'
GROUPS = ('heldout_free', 'ordinary_free', 'heldout_au_prompt')

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--per-target', type=int, default=4)
a = ap.parse_args()

for group in GROUPS:
    d = OUT / group
    rows = list(csv.DictReader((d / 'METASTRINGS.csv').open(encoding='utf8', newline='')))
    by_target = {}
    for r in rows:
        by_target.setdefault(r['target_dataset_index'], []).append(r)
    chosen = []
    for target, rs in by_target.items():
        rs = sorted(rs, key=lambda r: int(r['sample']))
        ac = [r for r in rs if r['au_top_and_cross'] == '1']
        if len(ac) > a.per_target:
            raise SystemExit(f'{group}: target {target} has {len(ac)} Au+cross designs, more than --per-target')
        rest = [r for r in rs if r['au_top_and_cross'] != '1'][:a.per_target - len(ac)]
        for r in ac:
            chosen.append({**r, 'reason': 'au_top_and_cross'})
        for r in rest:
            chosen.append({**r, 'reason': 'lowest_sample_number'})
    chosen.sort(key=lambda r: int(r['index']))
    for r in chosen:
        f = d / r['fsp_file']
        if not f.exists() or f.stat().st_size == 0:
            raise SystemExit(f'{f} missing or empty')

    cols = ['index', 'fsp_file', 'reason', 'target_dataset_index', 'sample', 'au_top', 'has_cross', 'au_top_and_cross', 'metastring']
    with (d / 'fdtd_subset.csv').open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(chosen)

    full = d / f'run_GC_nes_{group}.txt'
    if full.exists():   # SLURM templates are not distributed; skip the cluster script if none was generated
        raw = full.read_bytes()
        lines = re.findall(rb'^#SBATCH --array=[^\r\n]*', raw, flags=re.M)
        if len(lines) != 1:
            raise SystemExit(f'{full}: expected one #SBATCH --array line, found {len(lines)}')
        spec = ','.join(r['index'] for r in chosen)
        (d / f'run_GC_nes_{group}_subset.txt').write_bytes(raw.replace(lines[0], f'#SBATCH --array={spec}%4'.encode()))

    summary = {'group': group, 'per_target': a.per_target, 'targets': len(by_target), 'simulations': len(chosen),
               'au_top_and_cross_in_subset': sum(r['au_top_and_cross'] == '1' for r in chosen),
               'au_top_and_cross_in_all_designs': sum(r['au_top_and_cross'] == '1' for r in rows),
               'rule': 'per target: all Au-top + cross designs first, then lowest sample numbers',
               'note': 'Au-top + cross designs are over-represented in the subset; take composition rates from generation_summary.json.',
               'slurm_script': f'run_GC_nes_{group}_subset.txt'}
    (d / 'fdtd_subset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print(json.dumps(summary), flush=True)
