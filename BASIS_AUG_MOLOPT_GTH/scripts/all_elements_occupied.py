"""Occupied bands of every set of BASIS_AUG_MOLOPT_GTH and of its parent MOLOPT sets, for all elements of the file.

Test set (fixed before any run): for every element X of the aug file and every pseudopotential of X used there
(GTH-PBE-qN), the ten ACWF verification cells of X (Bosoni et al., Nat. Rev. Phys. 6, 45 (2024): unaries SC, FCC,
BCC, Diamond and oxides X2O, XO, X2O3, XO2, X2O5, XO3, PBE equilibrium volume) and every experimental crystal of
real_crystals.py (234 crystals, project 29, 0118) that contains X.

In each cell only the atoms of X change their basis; all other atoms keep the reference basis. Reference basis:
QZ-RPA where its pseudopotential has the same number of valence electrons, otherwise ccGRB-Q-qN. Variants of X: the
reference, every parent set of an aug entry of X (parents.json from parents_of_aug.py), the Ling-Slater
TZV2P-MOLOPT-SR-GTH of BASIS_MOLOPT_UCL where it exists, and every aug entry of X with this pseudopotential.
PBE, no spin polarisation, Fermi-Dirac 1000 K, Broyden mixing, Gamma-centred mesh n_i = ceil(12 A / |a_i|),
800 Ry, EPS_DEFAULT 1e-12.

Error of a run: at every k-point of the mesh, the occupied states (the lowest N/2 * N_k eigenvalues of the reference
run) measured from the highest occupied state of the same run, minus the same for the reference run; rms over all
occupied states and over the occupied states within 5 eV of the highest one.

usage: all_elements_occupied.py prepare [pilot] | evaluate
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/scratch/hpc-prf-metdyn/eprop2d1_Jan/06_CP2K_development/072_c2db_ao_basis_optimization_20261022')
E = ROOT / 'os_aug_molopt_20261207'
OUT = E / 'all_elements_occupied_20261209'
DATA = Path('/scratch/hpc-prf-metdyn/eprop2d1_Jan/06_CP2K_development/CP2K_GW_MAIN/data')
QZ_RPA = Path('/scratch/hpc-prf-dyncrys/eprop2d1_Jan/35_rpa_phonons/0016_pr6801_rebase_refs_20261208/data/BASIS_QZ_RPA')
CANDIDATE = E / 'candidate_20261209/BASIS_AUG_MOLOPT_GTH'
BENCH = Path('/scratch/hpc-prf-metdyn/eprop2d1_Jan/54_Claude/gw_p43_rpa_rirs_small_cell_full_kp/0118_overlap_condition_benchmark')
ACWF = BENCH / 'acwf/0-preliminary-do-not-run'
BASIS_FILES = [DATA / 'BASIS_MOLOPT', DATA / 'BASIS_MOLOPT_UCL', DATA / 'BASIS_MOLOPT_UZH_2026.1',
               DATA / 'BASIS_ccGRB_UZH', QZ_RPA, CANDIDATE, OUT / 'BASIS_UNCONTRACTED_AUG']
# valence electrons of the GTH-HF potentials that QZ-RPA was made for (HF_POTENTIALS)
QZ_RPA_Q = dict(B=3, C=4, N=5, O=6, F=7, Ne=8, Na=9, Mg=10, Al=11, Si=4, P=5, S=6, Cl=7, Ar=8, K=9, Ca=10, Sc=11,
                Ti=12, V=13, Cr=14, Mn=15, Fe=16, Co=17, Ni=18, Cu=19, Zn=20, Ga=21, Ge=22, As=5, Se=6, Br=7, Kr=8,
                Rb=9, Sr=10, Y=11, Zr=12, Nb=13, Mo=14, Tc=15, Ru=16, Rh=17, Pd=18, Ag=19, Cd=20, In=21, Sn=22, Sb=5,
                Te=6, I=7, Xe=8, Cs=9, Ba=10, Hf=12, Ta=13, W=14, Re=15, Os=16, Ir=17, Pt=18, Au=19, Hg=20, Tl=21,
                Pb=22, Bi=5)
SYMBOLS = ('X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr '
           'Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W '
           'Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn').split()
HA_EV = 27.211386245988
LANES = 12  # runs of 16 cores side by side on one 192-core node
NJOBS = 8

sys.path.insert(0, str(ROOT / 'optimizer_v1'))
sys.path.insert(0, str(E / 'scripts'))
sys.path.insert(0, str(BENCH))
from build_fit_cases_v1 import csr  # noqa: E402
from eval_all_elements import cp2k_bands  # noqa: E402
from real_crystals import real_crystals  # noqa: E402


def read_xsf(path):
    """Lattice vectors and cartesian positions (A) of an ACWF xsf file."""
    t = Path(path).read_text().split('\n')
    i = next(k for k, l in enumerate(t) if l.strip() == 'PRIMVEC')
    lat = np.array([[float(v) for v in t[i + 1 + r].split()] for r in range(3)])
    j = next(k for k, l in enumerate(t) if l.strip() == 'PRIMCOORD')
    atoms = []
    for r in range(int(t[j + 1].split()[0])):
        w = t[j + 2 + r].split()
        atoms.append((SYMBOLS[int(w[0])] if w[0].isdigit() else w[0], [float(v) for v in w[1:4]]))
    return lat, atoms


def cells_with(element):
    """ACWF cells and experimental crystals that contain the element: [(name, lattice, atoms)]."""
    out = []
    for kind, names in (('unaries', ('SC', 'FCC', 'BCC', 'Diamond')),
                        ('oxides', ('X2O', 'XO', 'X2O3', 'XO2', 'X2O5', 'XO3'))):
        for n in names:
            f = ACWF / kind / f'xsfs-{kind}-verification-PBE-v1' / f'{element}-{n}.xsf'
            if f.is_file():
                out.append((f'acwf-{n}',) + read_xsf(f))
    for name, (_, lat, atoms) in real_crystals().items():
        if any(el == element for el, _ in atoms):
            out.append((f'exp-{name}', np.asarray(lat, float), [(el, list(map(float, r))) for el, r in atoms]))
    return out


def aug_groups():
    """{(element, q, potential file): [first name of every aug entry]} of the candidate file."""
    groups, pseudo = {}, None
    for line in CANDIDATE.read_text().splitlines():
        if line.startswith('# pseudopotential:'):
            m = re.search(r'GTH-PBE-q(\d+) \((\S+)\)', line)
            pseudo = (int(m.group(1)), m.group(2))
        m = re.match(r'^([A-Z][a-z]?)\s+(aug-\S+)', line)
        if m:
            groups.setdefault((m.group(1), pseudo[0], pseudo[1]), []).append(m.group(2))
    return groups


def basis_names():
    """{(element, name): valences} of every basis set in BASIS_FILES (a name line is followed by the number of sets);
    valences = the N of every alias -qN on the name line (empty if no alias names one)."""
    names = {}
    for f in BASIS_FILES[:-1]:
        lines = [l.split('#')[0].split() for l in f.read_text().splitlines()]
        lines = [w for w in lines if w]
        for w, nxt in zip(lines, lines[1:]):
            if re.fullmatch(r'[A-Z][a-z]?', w[0]) and len(w) > 1 and len(nxt) == 1 and nxt[0].isdigit():
                valences = {int(m) for n in w[1:] for m in re.findall(r'-q(\d+)$', n)}
                names.update({(w[0], n): valences for n in w[1:]})
    return names


def reference_basis(element, q, names):
    """QZ-RPA if made for the same valence, else ccGRB-Q-qN, else all exponents of the aug entries of this element
    and valence as single functions (UNC-AUG-qN, written by uncontracted_aug_sets). QZVPP-MOLOPT-PBE-GTH-qN is not
    used: for Te q24 and Sb q23 it misses the semicore states by 2.9 / 0.84 eV rms against ABINIT 150 Ha
    (reference_planewave_check.py, ACWF FCC, 10 Dec 2026), while UNC-AUG agrees for As q23 / Se q24 within 13 meV."""
    if QZ_RPA_Q.get(element) == q:
        return 'QZ-RPA'
    for name in (f'ccGRB-Q-q{q}',):
        if (element, name) in names:
            return name
    return f'UNC-AUG-q{q}'


def uncontracted_aug_sets(groups, names):
    """Basis file with UNC-AUG-qN for every element and valence that has no QZ basis: one function per exponent
    and angular momentum of its aug entries."""
    from parents_of_aug import read_basis_file
    aug = read_basis_file(CANDIDATE)
    text = []
    for (element, q, _), augs in sorted(groups.items()):
        if reference_basis(element, q, names) != f'UNC-AUG-q{q}':
            continue
        exps = {}
        for a in augs:
            for lmin, lmax, nshell, e, c in aug[(element, a)]:
                for l in range(lmin, lmax + 1):
                    exps.setdefault(l, set()).update(round(float(x), 6) for x in e)
        text.append(f'{element} UNC-AUG-q{q}\n{len(exps)}')
        for l, ex in sorted(exps.items()):
            ex = sorted(ex, reverse=True)
            text.append(f'1 {l} {l} {len(ex)} {len(ex)}')
            text += [f'{x:12.6f} ' + ' '.join('1.0' if i == j else '0.0' for j in range(len(ex))) for i, x in enumerate(ex)]
    (OUT / 'BASIS_UNCONTRACTED_AUG').write_text('\n'.join(text) + '\n')


def partner_kind(element, groups, names):
    """Pseudopotential and basis of an atom that is not tested: the QZ-RPA valence if the aug file uses it, else
    the smallest valence of the aug file."""
    qs = sorted((q, f) for (e, q, f) in groups if e == element) or [(QZ_RPA_Q[element], 'GTH_POTENTIALS')]
    q, f = next(((q, f) for q, f in qs if q == QZ_RPA_Q.get(element)), qs[0])
    return q, f, reference_basis(element, q, names)


def kind_block(element, basis, q, potential_file):
    extra = f'      POTENTIAL_FILE_NAME {potential_file}\n' if potential_file != 'GTH_POTENTIALS' else ''
    return (f'    &KIND {element}\n      ELEMENT {element}\n      BASIS_SET {basis}\n      POTENTIAL GTH-PBE-q{q}\n'
            f'{extra}    &END KIND\n')


def cp2k_input(lat, atoms, kinds, nk):
    kpts = [(i / nk[0], j / nk[1], l / nk[2]) for i in range(nk[0]) for j in range(nk[1]) for l in range(nk[2])]
    files = ''.join(f'    BASIS_SET_FILE_NAME {f}\n' for f in BASIS_FILES)
    return f"""&GLOBAL
  PROJECT run
  RUN_TYPE ENERGY
  PRINT_LEVEL LOW
&END GLOBAL
&FORCE_EVAL
  METHOD Quickstep
  &DFT
{files}    POTENTIAL_FILE_NAME {DATA / 'GTH_POTENTIALS'}
    &MGRID
      CUTOFF 800
      REL_CUTOFF 60
      NGRIDS 5
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-12
    &END QS
    &KPOINTS
      SCHEME GENERAL
      FULL_GRID ON
      SYMMETRY OFF
      PARALLEL_GROUP_SIZE 0
{''.join(f'      KPOINT {a:.6f} {b:.6f} {c:.6f} 1.0{chr(10)}' for a, b, c in kpts)}    &END KPOINTS
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-7
      CHOLESKY OFF
      EPS_EIGVAL 1.0E-5
      MAX_SCF 500
      ADDED_MOS 20
      &DIAGONALIZATION
        ALGORITHM STANDARD
      &END DIAGONALIZATION
      &MIXING
        METHOD BROYDEN_MIXING
        ALPHA 0.2
        BETA 0.5
        NBROYDEN 8
      &END MIXING
      &SMEAR
        METHOD FERMI_DIRAC
        ELECTRONIC_TEMPERATURE 1000
      &END SMEAR
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
    &PRINT
      &KS_CSR_WRITE ON
        THRESHOLD 0
      &END KS_CSR_WRITE
      &S_CSR_WRITE ON
        THRESHOLD 0
      &END S_CSR_WRITE
    &END PRINT
  &END DFT
  &SUBSYS
    &CELL
      A {' '.join(f'{x:.8f}' for x in lat[0])}
      B {' '.join(f'{x:.8f}' for x in lat[1])}
      C {' '.join(f'{x:.8f}' for x in lat[2])}
      PERIODIC XYZ
    &END CELL
    &COORD
{''.join(f'      {el} {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}{chr(10)}' for el, r in atoms)}    &END COORD
{''.join(kinds)}  &END SUBSYS
&END FORCE_EVAL
"""


def prepare(pilot=False):
    groups, names = aug_groups(), basis_names()
    OUT.mkdir(parents=True, exist_ok=True)
    uncontracted_aug_sets(groups, names)
    parents = json.loads((E / 'scripts/parents.json').read_text())
    jobs = []
    for (element, q, pot), augs in sorted(groups.items()):
        ref = reference_basis(element, q, names)
        variants = {'REF': ref}
        for r in parents:
            if r['element'] == element and r['aug'] in augs:
                for f, n in r['parents']:
                    # parents made for another valence (q5 set of a q23 aug entry) cannot run with this potential
                    if 'GGA' not in n and 'MGGA' not in n and 'HYB' not in n and names.get((element, n), {q}) in (set(), {q}):
                        variants.setdefault('parent:' + n, n)
        if (element, f'TZV2P-MOLOPT-SR-GTH-q{q}') in names:
            variants['UCL:TZV2P-MOLOPT-SR-GTH'] = f'TZV2P-MOLOPT-SR-GTH-q{q}'
        for a in augs:
            variants['aug:' + a] = a
        for cell, lat, atoms in cells_with(element):
            nk = [max(1, int(np.ceil(12.0 / np.linalg.norm(v)))) for v in lat]
            others = {}
            for el in {el for el, _ in atoms} - {element}:
                pq, pf, pb = partner_kind(el, groups, names)
                others[el] = kind_block(el, pb, pq, pf)
            for tag, basis in variants.items():
                wd = OUT / f'{element}_q{q}' / cell / re.sub(r'[^A-Za-z0-9.-]+', '_', tag)
                jobs.append(dict(element=element, q=q, potential_file=pot, cell=cell, variant=tag, basis=basis, reference=ref,
                                 natom=len(atoms), nk=nk, workdir=str(wd),
                                 input=cp2k_input(lat, atoms, [kind_block(element, basis, q, pot)] + list(others.values()), nk)))
    if pilot:  # timing: reference runs of a few cells of increasing size
        refs = sorted((j for j in jobs if j['variant'] == 'REF'), key=lambda j: j['natom'] * np.prod(j['nk']))
        jobs = [refs[int(i)] for i in np.linspace(0, len(refs) - 1, 24)]
    out = OUT / ('pilot' if pilot else '')
    out.mkdir(parents=True, exist_ok=True)  # every run folder below is new (mkdir without exist_ok)
    for j in jobs:
        if pilot:
            j['workdir'] = str(out / Path(j['workdir']).relative_to(OUT))
        Path(j['workdir']).mkdir(parents=True)
        Path(j['workdir'], 'input.inp').write_text(j.pop('input'))
    (out / 'manifest.json').write_text(json.dumps(dict(runs=jobs), indent=1) + '\n')
    write_job_scripts(jobs, out, 1 if pilot else NJOBS)
    print('prepared', len(jobs), 'runs;', len(groups), 'element/pseudopotential groups;',
          len({(j['element'], j['q'], j['cell']) for j in jobs}), 'cells')
    return jobs


def write_job_scripts(jobs, out, njobs):
    """njobs one-node jobs; in each, LANES lanes of 16 MPI ranks x 1 thread run their share of the runs one after
    the other (largest cells first, spread round robin over jobs and lanes)."""
    template = (E / 'big_basis_check_20261208/run_0.sbatch').read_text()
    exe = re.search(r'(/\S+cp2k\.psmp)', template).group(1)
    header = template.split('\n( (cd ')[0].replace('--job-name=bigbasis', '--job-name=occall')
    header = header.replace('--ntasks=16', f'--ntasks={16 * LANES}').replace('--cpus-per-task=4', '--cpus-per-task=1')
    header = header.replace('--mem=400G', '--exclusive').replace('--time=04:00:00', '--time=08:00:00')
    header = header.replace('OMP_NUM_THREADS=4', 'OMP_NUM_THREADS=1')
    header = header.replace(str(E / 'big_basis_check_20261208'), str(out))
    assert f'--ntasks={16 * LANES}' in header and 'OMP_NUM_THREADS=1' in header and 'big_basis_check' not in header
    order = sorted(jobs, key=lambda j: -j['natom'] * int(np.prod(j['nk'])))
    for n in range(njobs):
        lanes = []
        for lane in range(LANES):
            mine = order[n + njobs * lane::njobs * LANES]
            cmds = [f'(cd {j["workdir"]} && srun --exact --nodes=1 --ntasks=16 --cpus-per-task=1 --mem-per-cpu=3800M --cpu-bind=cores '
                    f'{exe} -i input.inp -o output.out > cp2k.stdout 2> cp2k.stderr; echo DONE $? $SECONDS {j["workdir"]})'
                    for j in mine]
            lanes.append('( ' + ' ; '.join(cmds) + ' ) &')
        (out / f'run_{n}.sbatch').write_text(header + '\n' + '\n'.join(lanes) + '\nwait\necho OCCALL_FINISHED\n')


def run_result(r):
    wd = Path(r['workdir'])
    text = (wd / 'output.out').read_text(errors='replace') if (wd / 'output.out').is_file() else ''
    if 'PROGRAM ENDED AT' not in text or 'SCF run converged' not in text:
        return None
    nkp = int(np.prod(r['nk']))
    h, s = ([csr(wd / f'run-{kind}_SPIN_1_K_{k}-1_0.csr') for k in range(1, nkp + 1)] for kind in ('KS', 'S'))
    h, s = [(x + x.conj().T) / 2 for x in h], [(x + x.conj().T) / 2 for x in s]
    nel = int(round(float(re.findall(r'Number of electrons:\s+(\S+)', text)[-1])))
    return dict(etot=float(re.findall(r'ENERGY\| Total FORCE_EVAL \( QS \) energy \[hartree\]\s+(\S+)', text)[-1]),
                bands=cp2k_bands(h, s, nel // 2 + 4), nel=nel,
                min_overlap=min(float(np.linalg.eigvalsh(sk)[0]) for sk in s))


def compare(p, ref, nel):
    """Occupied-state errors of bands p against bands ref (both [k, band], eV)."""
    nocc = nel * ref.shape[0] // 2  # lowest N/2 * N_k states of the reference are occupied
    occ = np.zeros(ref.shape, bool)
    occ.flat[np.argsort(ref, axis=None)[:nocc]] = True
    homo_ref, homo_p = ref[occ].max(), p[occ].max()
    d = (p - homo_p) - (ref - homo_ref)
    top = occ & (ref >= homo_ref - 5)
    return dict(occ_rms=1000 * float(np.sqrt(np.mean(d[occ] ** 2))), occ_max=1000 * float(np.abs(d[occ]).max()),
                occ_rms_top5=1000 * float(np.sqrt(np.mean(d[top] ** 2))))


def evaluate_cell(runs):
    data = {r['variant']: run_result(r) for r in runs}
    ref = data.get('REF')
    rows = []
    for r in runs:
        d = data[r['variant']]
        row = {k: v for k, v in r.items() if k != 'input'}
        if d is None or ref is None:
            rows.append(dict(row, status='FAILED' if d is None else 'NO_REFERENCE'))
            continue
        rows.append(dict(row, status='OK', de_mev_per_atom=(d['etot'] - ref['etot']) * HA_EV * 1000 / r['natom'],
                         min_overlap=d['min_overlap'], **compare(d['bands'], ref['bands'], ref['nel'])))
    return rows


def evaluate():
    from multiprocessing import Pool
    runs = json.loads((OUT / 'manifest.json').read_text())['runs']
    cells = {}
    for r in runs:
        cells.setdefault((r['element'], r['q'], r['cell']), []).append(r)
    with Pool(32) as pool:
        rows = [x for part in pool.map(evaluate_cell, list(cells.values())) for x in part]
    (OUT / 'results.json').write_text(json.dumps(dict(rows=rows), indent=1) + '\n')
    print(sum(r['status'] == 'OK' for r in rows), 'of', len(rows), 'runs OK')


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(pilot=len(sys.argv) > 2 and sys.argv[2] == 'pilot')
    else:
        evaluate()
