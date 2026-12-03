"""Make clean cluster-upload folders with only the 200 chosen designs per hold-out group, renumbered 0-199.

Source (unchanged): MetaGPT_Holdout_AuCross/FDTD/<group>/  (400 built .fsp files + fdtd_subset.csv)
Output:             MetaGPT_Holdout_AuCross/FDTD_upload/HoldoutAuCross_<group>_n200/
  Absorber_0.fsp ... Absorber_199.fsp     byte-identical copies of the chosen designs, in original index order
  index_map.csv                           new index -> original Absorber index, target, sample, reason, metastring
  run_GC_nes_<group>_n200.txt             the original SLURM script with --array=0-199%4,
                                          CODEDIR -> .../HoldoutAuCross_<group>_n200/ (written only if the
                                          generation step produced run_GC_nes_<group>.txt)

The cluster folder name has the suffix _n200 so the renumbered files can never be mixed with the
old 400-file folders already on the cluster (Absorber_5 there is a different design).

Usage:  python -u prepare_holdout_upload.py
"""
from pathlib import Path
import csv, hashlib, json, re, shutil, sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
SRC = C.OUTPUTS / 'MetaGPT_Holdout_AuCross' / 'FDTD'
DST = C.OUTPUTS / 'MetaGPT_Holdout_AuCross' / 'FDTD_upload'
GROUPS = ('heldout_free', 'ordinary_free', 'heldout_au_prompt')
CONCURRENT = 4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


summary = {}
for group in GROUPS:
    src = SRC / group
    name = f'HoldoutAuCross_{group}_n200'
    out = DST / name
    if out.exists():
        raise SystemExit(f'{out} already exists; delete it first to rebuild.')
    out.mkdir(parents=True)

    rows = list(csv.DictReader((src / 'fdtd_subset.csv').open(encoding='utf8', newline='')))
    rows.sort(key=lambda r: int(r['index']))
    mapping = []
    for new, r in enumerate(rows):
        a, b = src / f"Absorber_{r['index']}.fsp", out / f'Absorber_{new}.fsp'
        shutil.copy2(a, b)
        if sha(a) != sha(b):
            raise SystemExit(f'copy mismatch {a} -> {b}')
        mapping.append({'new_index': new, 'new_fsp_file': b.name, 'original_index': int(r['index']),
                        'original_fsp_file': a.name, 'reason': r['reason'],
                        'target_dataset_index': r['target_dataset_index'], 'sample': r['sample'],
                        'au_top': r['au_top'], 'has_cross': r['has_cross'], 'au_top_and_cross': r['au_top_and_cross'],
                        'metastring': r['metastring']})
    with (out / 'index_map.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(mapping[0]))
        w.writeheader()
        w.writerows(mapping)

    slurm_src = src / f'run_GC_nes_{group}.txt'
    # SLURM templates are not distributed; skip the cluster script if none was generated.
    raw = slurm_src.read_bytes() if slurm_src.exists() else None
    if raw is not None:
        arr = re.findall(rb'^#SBATCH --array=[^\r\n]*', raw, flags=re.M)
        old_dir = f'HoldoutAuCross_{group}/'.encode()
        if len(arr) != 1 or raw.count(old_dir) != 1:
            raise SystemExit(f'{group}: unexpected SLURM template')
        script = raw.replace(arr[0], f'#SBATCH --array=0-{len(rows) - 1}%{CONCURRENT}'.encode()).replace(old_dir, f'{name}/'.encode())
        # Site-specific licence settings (e.g. ANSYSLMD_LICENSE_FILE) belong in the SLURM template, not here.
        (out / f'run_GC_nes_{group}_n200.txt').write_bytes(script)

    summary[group] = {'folder': name, 'designs': len(rows),
                      'au_top_and_cross': sum(m['au_top_and_cross'] == '1' for m in mapping),
                      'array': f'0-{len(rows) - 1}%{CONCURRENT}'}
    print(group, json.dumps(summary[group]), flush=True)

(DST / 'upload_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
