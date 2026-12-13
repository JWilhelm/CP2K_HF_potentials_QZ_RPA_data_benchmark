"""Band errors of every set of BASIS_AUG_MOLOPT_GTH (current CP2K master) and of its parent sets in energy windows,
on the fixed test set of all_elements_occupied.py (ACWF cells + experimental crystals of every element of the file).

Windows, energies measured from the highest occupied state of the same run, errors against the reference run
(QZ-RPA / ccGRB-Q / UNC-AUG, see all_elements_occupied.reference_basis):
  valence   occupied states down to -5 eV
  occ15     occupied states down to -15 eV, plus always the filled d shell of every atom
  occ20     occupied states down to -20 eV, plus always the filled d shell of every atom
  cond2, cond5, cond10   unoccupied states up to 2, 5, 10 eV above the lowest unoccupied state (high states far
            above the gap are not described by any Gaussian set; cond2 and cond5 are the windows that matter)
The filled d shell (Zn ... Bi with the d electrons in the pseudopotential, e.g. Ge 3d near -25 eV) is found by
counting: at every k-point the top n states of the reference, n = occupied orbitals of all atoms without their s/p
semicore orbitals; the lower window edge is moved down to the deepest of these states.
All eigenvalues come from the KS and overlap matrices that every run writes (full spectrum, no ADDED_MOS limit).

The Fe, Co, Ni, Ru, Rh, Pd, Re, Ir entries of the running check are refitted candidates; for these the sets of the
current CP2K master are run here as extra variants 'master:<name>' in the same cells.

usage: aug_window_benchmark.py prepare_master | evaluate
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import all_elements_occupied as occ  # noqa: E402

MASTER = occ.E / 'data_cp2k_master_20261209/BASIS_AUG_MOLOPT_GTH'
OUT = occ.OUT / 'master_sets'
WINDOWS = dict(valence=-5.0, occ15=-15.0, occ20=-20.0)
COND = dict(cond2=2.0, cond5=5.0, cond10=10.0)

# electrons of the outer s, p and (n-1)d shells (everything above the s/p semicore); for the d-block and the
# p-block after it the full d shell counts as valence
VALENCE_WITH_D = {}
for row in ('H He', 'Li Be B C N O F Ne', 'Na Mg Al Si P S Cl Ar', 'K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr', 'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe',
            'Cs Ba'):
    VALENCE_WITH_D.update({e: i + 1 for i, e in enumerate(row.split())})
VALENCE_WITH_D.update({e: i + 4 for i, e in enumerate('Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po'.split())})
VALENCE_WITH_D['La'] = 3


def changed_entries():
    """(element, name) of the candidate file whose basis differs from the current CP2K master."""
    def blocks(path):
        out, cur = {}, None
        for line in Path(path).read_text().splitlines():
            w = line.split()
            if not w or line.lstrip().startswith('#'):
                continue
            if len(w) >= 2 and re.fullmatch(r'[A-Z][a-z]?', w[0]) and not re.match(r'[-0-9.]', w[1]):
                cur = (w[0], w[1])
                out[cur] = []
            elif cur:
                out[cur].append(w)
        return out
    a, b = blocks(MASTER), blocks(occ.CANDIDATE)
    return sorted(k for k in a if k in b and a[k] != b[k])


def prepare_master():
    changed = changed_entries()
    runs = json.loads((occ.OUT / 'manifest.json').read_text())['runs']
    jobs = []
    for r in runs:
        if r['variant'].startswith('aug:') and (r['element'], r['basis']) in changed:
            wd = Path(r['workdir']).parent / ('master_' + Path(r['workdir']).name)
            inp = (Path(r['workdir']) / 'input.inp').read_text()
            assert str(occ.CANDIDATE) in inp
            wd.mkdir()
            (wd / 'input.inp').write_text(inp.replace(str(occ.CANDIDATE), str(MASTER)))
            jobs.append(dict(r, variant='master:' + r['basis'], workdir=str(wd)))
    OUT.mkdir()
    (OUT / 'manifest.json').write_text(json.dumps(dict(runs=jobs), indent=1) + '\n')
    occ.write_job_scripts(jobs, OUT, 2)
    for f in OUT.glob('run_*.sbatch'):
        t = f.read_text().replace('--job-name=occall', '--job-name=augmaster').replace('--time=08:00:00', '--time=06:00:00')
        f.write_text(t.replace('srun --exact', 'srun --input=none --exact'))
    print('prepared', len(jobs), 'runs of', len(changed), 'changed entries')


def spectrum(r):
    """Full spectrum (eV) at every k-point, number of electrons, smallest overlap eigenvalue; None if not converged."""
    wd = Path(r['workdir'])
    text = (wd / 'output.out').read_text(errors='replace') if (wd / 'output.out').is_file() else ''
    if 'PROGRAM ENDED AT' not in text or 'SCF run converged' not in text:
        return None
    if (wd / 'spectrum.npz').is_file():  # stored by store_spectra.py, CSR files deleted
        x = np.load(wd / 'spectrum.npz')
        return dict(bands=x['bands'], nel=int(x['nel']), min_overlap=float(x['min_overlap']))
    nkp = int(np.prod(r['nk']))
    h, s = ([occ.csr(wd / f'run-{kind}_SPIN_1_K_{k}-1_0.csr') for k in range(1, nkp + 1)] for kind in ('KS', 'S'))
    h, s = [(x + x.conj().T) / 2 for x in h], [(x + x.conj().T) / 2 for x in s]
    nel = int(round(float(re.findall(r'Number of electrons:\s+(\S+)', text)[-1])))
    bands = [occ.cp2k_bands([hk], [sk], hk.shape[0])[0] for hk, sk in zip(h, s)]
    n = min(len(b) for b in bands)  # overlap eigenvalues below 1e-5 are dropped, as EPS_EIGVAL in the run
    return dict(bands=np.array([b[:n] for b in bands]), nel=nel, min_overlap=min(float(np.linalg.eigvalsh(x)[0]) for x in s))


def valence_orbitals(r):
    """Occupied orbitals per cell above the s/p semicore: sum over atoms of the valence electrons including the
    filled d shell, never more than the pseudopotential valence."""
    inp = (Path(r['workdir']) / 'input.inp').read_text()
    q = {k: int(v) for k, v in re.findall(r'&KIND (\S+)\n(?:.*\n)*?\s+POTENTIAL GTH-PBE-q(\d+)', inp)}
    atoms = re.findall(r'^\s+([A-Z][a-z]?)\s+[-0-9.]+\s+[-0-9.]+\s+[-0-9.]+\s*$',
                       inp.split('&COORD')[1].split('&END COORD')[0], re.M)
    return sum(min(q[a], VALENCE_WITH_D[a]) for a in atoms) / 2


def window_errors(p, ref, nel, nval):
    """rms and largest error (meV) in each window; bands as [k, n] in eV. The windows are defined on the reference
    spectrum; states of a window that lie above the last state of the tested basis are counted as missing."""
    occ_full = np.zeros(ref.shape, bool)
    occ_full.flat[np.argsort(ref, axis=None)[:nel * ref.shape[0] // 2]] = True
    e_full = ref - ref[occ_full].max()
    lumo = e_full[~occ_full].min()
    n = min(p.shape[1], ref.shape[1])
    p, ref, e, occ_mask = p[:, :n], ref[:, :n], e_full[:, :n], occ_full[:, :n]
    d = (p - p[occ_mask].max()) - e
    # odd electron count: half-filled top orbital counts once, never more states than are occupied
    nd = min(int(np.ceil(nval * e.shape[0] - 1e-9)), int(occ_mask.sum()))
    # deepest of the top nval * N_k occupied states (the valence including the filled d shells)
    d_bottom = float(np.sort(e[occ_mask])[-nd])
    out = {}
    for name, lo in WINDOWS.items():
        lo = min(lo, d_bottom) if name != 'valence' else lo
        m = occ_mask & (e >= lo - 1e-9)
        out[name] = dict(rms=1000 * float(np.sqrt(np.mean(d[m] ** 2))), max=1000 * float(np.abs(d[m]).max()),
                         bottom_ev=float(lo), nstates=int(m.sum()))
    top = e_full[:, -1].min()  # conduction window must lie inside the spectrum of the reference at every k
    for name, width in COND.items():
        cond_full = ~occ_full & (e_full <= lumo + width)
        m = cond_full[:, :n]
        out[name] = dict(rms=1000 * float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else None,
                         max=1000 * float(np.abs(d[m]).max()) if m.any() else None,
                         complete=bool(top >= lumo + width), nstates=int(m.sum()),
                         missing=int(cond_full[:, n:].sum()))
    out['d_shell_bottom_ev'] = float(d_bottom)
    return out


def failure_reason(r):
    """CP2K abort message of a run without a converged spectrum."""
    out = Path(r['workdir']) / 'output.out'
    text = out.read_text(errors='replace') if out.is_file() else ''
    m = re.search(r'\\___/ +(.+?) *\*\n', text)
    return m.group(1) if m else ('no output' if not text else 'did not end')


def evaluate_cell(runs):
    data = {r['variant']: spectrum(r) for r in runs}
    ref = data.get('REF')
    rows = []
    for r in runs:
        d = data[r['variant']]
        row = {k: v for k, v in r.items() if k != 'input'}
        if d is None or ref is None:
            rows.append(dict(row, status='FAILED', reason=failure_reason(r)) if d is None else dict(row, status='NO_REFERENCE'))
            continue
        rows.append(dict(row, status='OK', min_overlap=d['min_overlap'],
                         **window_errors(d['bands'], ref['bands'], ref['nel'], valence_orbitals(r))))
    return rows


def evaluate():
    import os
    from multiprocessing import Pool
    runs = json.loads((occ.OUT / 'manifest.json').read_text())['runs'] + json.loads((OUT / 'manifest.json').read_text())['runs']
    cells = {}
    for r in runs:
        cells.setdefault((r['element'], r['q'], r['cell']), []).append(r)
    with Pool(int(os.environ['SLURM_CPUS_PER_TASK'])) as pool:
        rows = [x for part in pool.map(evaluate_cell, list(cells.values()), chunksize=1) for x in part]
    (OUT / 'results_windows.json').write_text(json.dumps(dict(rows=rows), indent=1) + '\n')
    print(sum(r['status'] == 'OK' for r in rows), 'of', len(rows), 'runs OK')


if __name__ == '__main__':
    {'prepare_master': prepare_master, 'evaluate': evaluate}[sys.argv[1]]()
