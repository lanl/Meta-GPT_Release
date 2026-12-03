import sys, json
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repository root (config.py)
import config as C
sys.path.append(str(C.LUMAPI))  # set METAGPT_LUMAPI to Lumerical's api/python folder
import lumapi
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fsp = sys.argv[1]; c = 299792458.0
fdtd = lumapi.FDTD(filename=fsp, hide=True)
try:
    lam = np.linspace(400e-9, 2600e-9, 2201); f = c / lam; fmin, fmax = c/2600e-9, c/400e-9
    mat = 'Au (Gold) - Palik'
    data = np.squeeze(fdtd.getindex(mat, f))
    res = {}
    fits = {}
    for tol, mc in [(0.1, 6), (0.01, 10), (0.001, 10)]:
        cp = fdtd.copymaterial(mat)
        fdtd.setmaterial(cp, 'tolerance', tol); fdtd.setmaterial(cp, 'max coefficients', mc)
        fit = np.squeeze(fdtd.getfdtdindex(cp, f, fmin, fmax)); fits[(tol, mc)] = fit
        rel = np.abs(fit**2 - data**2) / np.abs(data**2)
        res[f'tol {tol}, max coeff {mc}'] = {'rms_rel_eps': round(float(np.sqrt(np.mean(rel**2))), 4), 'max_rel_eps': round(float(rel.max()), 3),
            'at_nm': round(float(lam[rel.argmax()]*1e9)), 'negative_k_points': int((fit.imag < 0).sum()),
            'frac_points_err>10%': round(float((rel > 0.1).mean()), 3)}
    print(json.dumps(res, indent=2))
    # raw sampled data points of Palik in range
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for (tol, mc), fit in fits.items():
        e = fit**2
        ax[0].plot(lam*1e9, e.real, label=f'fit tol {tol}, {mc} coeff'); ax[1].plot(lam*1e9, e.imag, label=f'fit tol {tol}, {mc} coeff')
    ed = data**2
    ax[0].plot(lam*1e9, ed.real, 'k--', label='Palik data'); ax[1].plot(lam*1e9, ed.imag, 'k--', label='Palik data')
    ax[0].set_title('Re(eps) Au Palik'); ax[1].set_title('Im(eps) Au Palik')
    for a in ax: a.set_xlabel('wavelength (nm)'); a.legend(fontsize=7)
    ax[0].set_ylim(-200, 10); ax[1].set_ylim(-5, 40)
    fig.tight_layout(); fig.savefig(fsp.replace('.fsp', '_palik_fit.png'), dpi=120)
    # zoomed visible
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    m = lam < 1000e-9
    for (tol, mc), fit in fits.items():
        e = fit**2; ax[0].plot(lam[m]*1e9, e.real[m], label=f'fit tol {tol}, {mc} coeff'); ax[1].plot(lam[m]*1e9, e.imag[m], label=f'fit tol {tol}, {mc} coeff')
    ax[0].plot(lam[m]*1e9, ed.real[m], 'k--', label='Palik data'); ax[1].plot(lam[m]*1e9, ed.imag[m], 'k--', label='Palik data')
    for a in ax: a.set_xlabel('wavelength (nm)'); a.legend(fontsize=7)
    ax[0].set_title('Re(eps), 400-1000 nm'); ax[1].set_title('Im(eps), 400-1000 nm')
    fig.tight_layout(); fig.savefig(fsp.replace('.fsp', '_palik_fit_zoom.png'), dpi=120)
finally:
    fdtd.close()
