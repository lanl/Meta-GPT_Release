import sys, json
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root (config.py)
import config as C
sys.path.append(str(C.LUMAPI))  # set METAGPT_LUMAPI to Lumerical's api/python folder
import lumapi
fsp = sys.argv[1]
c = 299792458.0
fdtd = lumapi.FDTD(filename=fsp, hide=True)
try:
    out = {}
    # which structures use gold
    n = int(fdtd.getnumber())
    used = {}
    fdtd.selectall()
    names = []
    for i in range(1, n + 1):
        try:
            nm = fdtd.get('name', i); mat = fdtd.get('material', i)
            used.setdefault(mat, []).append(nm)
        except Exception:
            pass
    out['materials_used'] = {k: len(v) for k, v in used.items()}
    fdtd.select('p-pol')
    lmin, lmax = fdtd.get('wavelength start'), fdtd.get('wavelength stop')
    out['source_range_nm'] = [lmin * 1e9, lmax * 1e9]
    fmin, fmax = c / lmax, c / lmin
    lam = np.linspace(lmin, lmax, 800)
    f = c / lam
    for mat in ['Au (Gold) - Palik', 'Au (Gold) - Johnson and Christy']:
        r = {}
        for p in ['type', 'tolerance', 'max coefficients', 'improved numerical stability', 'imaginary weight', 'specify fit range']:
            try:
                v = fdtd.getmaterial(mat, p); r[p] = v if isinstance(v, str) else float(np.squeeze(v))
            except Exception as e:
                r[p] = f'n/a'
        data = np.squeeze(fdtd.getindex(mat, f))
        fit = np.squeeze(fdtd.getfdtdindex(mat, f, fmin, fmax))
        ed, ef = data**2, fit**2
        rel = np.abs(ef - ed) / np.abs(ed)
        r['rms_rel_error_permittivity'] = float(np.sqrt(np.mean(rel**2)))
        r['max_rel_error_permittivity'] = float(rel.max())
        r['wavelength_of_max_error_nm'] = float(lam[rel.argmax()] * 1e9)
        r['rms_rel_error_n'] = float(np.sqrt(np.mean((np.abs(fit.real - data.real) / np.abs(data.real))**2)))
        r['rms_rel_error_k'] = float(np.sqrt(np.mean((np.abs(fit.imag - data.imag) / np.abs(data.imag))**2)))
        for w in [400, 500, 600, 800, 1000, 1500, 2000, 2600]:
            k = np.argmin(np.abs(lam - w * 1e-9))
            r[f'n+ik @{w}nm data / fit'] = f'{data[k].real:.3f}+{data[k].imag:.3f}i / {fit[k].real:.3f}+{fit[k].imag:.3f}i'
        out[mat] = r
        np.savez(fsp.replace('.fsp', f"_{mat.split(' - ')[1].replace(' ', '_')}.npz"), wavelength_nm=lam * 1e9, data=data, fit=fit)
    print(json.dumps(out, indent=2))
finally:
    fdtd.close()
