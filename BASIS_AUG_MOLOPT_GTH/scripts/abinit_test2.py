#!/usr/bin/env python3
"""ABINIT plane waves as the reference of the window benchmark (test 2) in every cell.

Until now test 2 measured every aug set against a large Gaussian basis (QZ-RPA / ccGRB-Q / UNC-AUG). For Ag, Cd,
Ga q13, Cs and others that reference itself is 20-150 meV off ABINIT in the fcc crystal, so the error shown was the
reference's. Jan, 10 Dec 2026: ABINIT 150 Ha as the reference for ALL cells of test 2.

For every cell (every REF run of all_elements_occupied.py): ABINIT 10.4.7, the same cell and atoms as the CP2K input,
the same GTH-PBE-qN potentials (psp10 written by abinit_uzh.psp10 from the CP2K potential file of the run), PBE,
Fermi-Dirac 1000 K, ecut 150 Ha, self-consistent on the k points of the CP2K run in the same order (kptopt 0), enough
bands for the conduction window (number_of_bands of reference_planewave_check.py, checked in evaluate). No density
or wavefunction file is kept.

  prepare   inputs and run_<n>.sbatch (claim lanes over one order file, largest cells first)
  evaluate  every CP2K variant of the cell (aug sets, sets of the current CP2K master, parents, REF) against ABINIT
            in the windows of aug_window_benchmark.window_errors -> results_windows_abinit.json
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import all_elements_occupied as occ  # noqa: E402
import aug_window_benchmark as awb  # noqa: E402
from reference_planewave_check import number_of_bands  # noqa: E402

sys.path.insert(0, str(occ.E / 'uzh_tzv2p_check_20261209/scripts'))
from abinit_uzh import TSMEAR, eigenvalues, psp10  # noqa: E402
from uzh_tzv2p_check import potentials  # noqa: E402

OUT = occ.OUT / 'abinit_reference'
LANES = 12


def structure(inp):
    """Lattice (rows, Angstrom), atoms [(element, cartesian position)], {element: (q, potential file)}."""
    lat = np.array([[float(x) for x in re.search(rf'\n\s+{a}\s+(\S+)\s+(\S+)\s+(\S+)\n', inp.split('&CELL')[1]).groups()]
                    for a in 'ABC'])
    kinds = {}
    for name, body in re.findall(r'&KIND (\S+)\n((?:.*\n)*?)\s*&END KIND', inp):
        element = re.search(r'ELEMENT (\S+)', body).group(1)
        kinds[name] = (element, int(re.search(r'POTENTIAL GTH-PBE-q(\d+)', body).group(1)))
    coord = inp.split('&COORD')[1].split('&END COORD')[0]
    atoms = [(kinds[k][0], np.array([float(x), float(y), float(z)]), kinds[k][1])
             for k, x, y, z in re.findall(r'(?m)^\s+(\S+)\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*$', coord)]
    files = [Path(p).name for p in re.findall(r'POTENTIAL_FILE_NAME (\S+)', inp)]
    return lat, atoms, files


def abinit_input(lat, atoms, nk, nband, names):
    species = list(dict.fromkeys((el, q) for el, _, q in atoms))
    kpts = [(i / nk[0], j / nk[1], l / nk[2]) for i in range(nk[0]) for j in range(nk[1]) for l in range(nk[2])]
    xred = np.linalg.solve(lat.T, np.array([r for _, r, _ in atoms]).T).T
    return '\n'.join([
        'ecut 150', 'acell 3*1.0 angstrom', 'rprim', *(' '.join(f'{x:.10f}' for x in v) for v in lat),
        f'natom {len(atoms)}', f'ntypat {len(species)}', 'znucl ' + ' '.join(str(occ.SYMBOLS.index(e)) for e, _ in species),
        'typat ' + ' '.join(str(species.index((el, q)) + 1) for el, _, q in atoms), 'xred',
        *(' '.join(f'{x:.10f}' for x in r) for r in xred), 'ixc 11', 'nsppol 1', 'nspinor 1', 'occopt 3',
        f'tsmear {TSMEAR:.8f}', f'nband {nband}', 'nbdbuf 4', 'nstep 300', 'tolvrs 1.0d-10', 'kptopt 0',
        f'nkpt {len(kpts)}', 'kpt', *(f'{a:.6f} {b:.6f} {c:.6f}' for a, b, c in kpts), f'wtk {len(kpts)}*1',
        'chkprim 0', 'prtwf 0', 'prtden 0', 'prteig 1', 'enunit 0', 'pseudos "' + ', '.join(names[s] for s in species) + '"', ''])


def prepare():
    runs = json.loads((occ.OUT / 'manifest.json').read_text())['runs']
    pots = {}
    OUT.mkdir()
    jobs = []
    for r in runs:
        if r['variant'] != 'REF':
            continue
        inp = (Path(r['workdir']) / 'input.inp').read_text()
        lat, atoms, files = structure(inp)
        nel = sum(q for _, _, q in atoms)
        wd = OUT / Path(r['workdir']).relative_to(occ.OUT).parent
        wd.mkdir(parents=True)
        names = {}
        for el, q in dict.fromkeys((el, q) for el, _, q in atoms):
            found = [f for f in files if (el, q) in pots.setdefault(f, potentials(f))]
            assert found, (r['workdir'], el, q)
            names[(el, q)] = f'{el}_q{q}.psp10'
            (wd / names[(el, q)]).write_text(psp10(el, q, pots[found[0]][(el, q)]))
        nband = number_of_bands(nel, abs(np.linalg.det(lat)))
        (wd / 'input.abi').write_text(abinit_input(lat, atoms, r['nk'], nband, names))
        jobs.append(dict(element=r['element'], q=r['q'], potential_file=r['potential_file'], cell=r['cell'], nel=nel,
                         nband=nband, nk=r['nk'], natom=len(atoms), workdir=str(wd), ref=r['workdir'],
                         cost=float(len(atoms) * nband * np.prod(r['nk']))))
    (OUT / 'manifest.json').write_text(json.dumps(dict(runs=jobs), indent=1) + '\n')
    (OUT / 'order.txt').write_text(''.join(j['workdir'] + '\n' for j in sorted(jobs, key=lambda j: -j['cost'])))
    header = (occ.OUT / 'unc_ref.sbatch').read_text().split('\ncd ')[0]
    header = re.sub(r'--job-name=\S+', '--job-name=abiref', header)
    header = re.sub(r'--output=\S+', f'--output={OUT}/abiref-%j.out', header)
    header = re.sub(r'--account=\S+', f"--account={os.environ['SLURM_ACCOUNT']}", header)
    header = re.sub(r'--partition=\S+', '--partition=normal', header)
    header = re.sub(r'--qos=\S+', '--qos=nhr_high_normal', header)
    header = re.sub(r'--ntasks=\d+', '--ntasks=192', header)
    header = re.sub(r'--time=\S+', '--time=12:00:00', header)
    lane = ('lane() { while read wd; do mkdir "$wd/claim" 2>/dev/null || continue; '
            '(cd "$wd" && srun --input=none --exact --nodes=1 --ntasks=16 --cpus-per-task=1 --mem-per-cpu=3800M '
            '--cpu-bind=cores abinit input.abi > abinit.stdout 2> abinit.stderr; rc=$?; rm -f *_DEN *_WFK; '
            f'echo DONE $rc $SECONDS $wd); done < {OUT}/order.txt; }}\n')
    (OUT / 'run.sbatch').write_text(header + '\nmodule load chem ABINIT/10.4.7-foss-2025b\n' + lane +
                                    ''.join('lane &\n' for _ in range(LANES)) + 'wait\necho ABIREF_FINISHED\n')
    print('prepared', len(jobs), 'ABINIT runs, cost units', sum(j['cost'] for j in jobs))


def abinit_bands(job):
    wd = Path(job['workdir'])
    abo = (wd / 'input.abo').read_text(errors='replace') if (wd / 'input.abo').is_file() else ''
    if 'Calculation completed' not in abo:
        return None
    return eigenvalues(wd / 'inputo_EIG', int(np.prod(job['nk'])))[:, :-4]


def evaluate_cell(args):
    job, runs = args
    ref = abinit_bands(job)
    rows = []
    for r in runs:
        row = {k: v for k, v in r.items() if k != 'input'}
        if ref is None:
            rows.append(dict(row, status='NO_REFERENCE', reason='ABINIT did not finish'))
            continue
        d = awb.spectrum(r)
        if d is None:
            rows.append(dict(row, status='FAILED', reason=awb.failure_reason(r)))
            continue
        assert d['nel'] == job['nel'], (r['workdir'], d['nel'], job['nel'])
        rows.append(dict(row, status='OK', min_overlap=d['min_overlap'],
                         **awb.window_errors(d['bands'], ref, job['nel'], awb.valence_orbitals(r))))
    return rows


def evaluate():
    from multiprocessing import Pool
    jobs = {j['ref']: j for j in json.loads((OUT / 'manifest.json').read_text())['runs']}
    runs = json.loads((occ.OUT / 'manifest.json').read_text())['runs'] + json.loads((awb.OUT / 'manifest.json').read_text())['runs']
    cells = {}
    for r in runs:
        cells.setdefault((r['element'], r['q'], r['potential_file'], r['cell']), []).append(r)
    work = []
    for cell_runs in cells.values():
        ref, = [r for r in cell_runs if r['variant'] == 'REF']
        work.append((jobs[ref['workdir']], cell_runs))
    with Pool(int(os.environ['SLURM_CPUS_PER_TASK'])) as pool:
        rows = [x for part in pool.map(evaluate_cell, work, chunksize=1) for x in part]
    (OUT / 'results_windows_abinit.json').write_text(json.dumps(dict(rows=rows), indent=1) + '\n')
    print(sum(r['status'] == 'OK' for r in rows), 'of', len(rows), 'runs OK;',
          sum(abinit_bands(j) is None for j in jobs.values()), 'of', len(jobs), 'ABINIT runs missing')


if __name__ == '__main__':
    {'prepare': prepare, 'evaluate': evaluate}[sys.argv[1]]()
