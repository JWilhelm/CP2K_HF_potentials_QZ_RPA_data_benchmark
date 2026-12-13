#!/usr/bin/env python3
"""Ghost-state test of a refitted GTH-HF potential in PySCF (generalised from 0125 ghost_check_ba.py).

Free atom (UHF and PBE/UKS, ground-state spin), with the potential of a CP2K potential file:
  qzs       QZ-RPA basis of 0088 (moderate exponents),
  sel_comb  common basis dyall-cv4z + ccGRB-Q primitives (tight functions of every l up to f),
and the all-electron atom ref_comb (sfX2C1e, common basis). A ghost state is bound by tight functions: the total energy
drops (E(sel_comb) - E(qzs) < -0.05 Ha), the lowest occupied orbital moves (> 1 eV), or, for elements without f
electrons in the core, the lowest f orbital lies more than 1 eV below the all-electron one.
Small core (third argument small-core; the QZ-RPA basis has no semicore functions, so no qzs atom): ghost if in HF the
lowest occupied pseudo-orbital in sel_comb lies more than 1 eV below the all-electron orbital of the same shell (the
lowest one above the core the potential removes), or if the pseudo-atom binds an f state (lowest f below 0) that the
all-electron atom does not have (elements without f electrons in the core). The shell test is HF only: in PBE the
Hartree-Fock core-valence exchange inside the potential puts the semicore d shell 5-9 eV below the all-electron PBE one for
the published and the refitted potentials alike (0140, 28 Nov 2026); the unbound f orbitals (+14 to +22 eV) depend on
the basis and say nothing about ghost states.
Usage: ghost_check.py <element> <potential file|none> [small-core]   (in the 0140 run folder; one line per calculation,
verdict last)
"""
import sys

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import elements, nist

from exact_rpa_curve import basis_and_potential
from hf_molecule import replaced_potentials

GROUND_STATE_SPIN = {"Cs": 1, "Ca": 0, "In": 1, "Sn": 2, "Cd": 0, "Hg": 0, "Sb": 3, "Te": 2, "I": 1, "Po": 2, "At": 1,
                     "Bi": 3, "B": 1, "Al": 1, "Ta": 3, "O": 2, "F": 1}
CORE_F = {"Hg", "Po", "At", "Bi", "Ta"}  # the all-electron lowest f orbital is a core 4f orbital
HARTREE_EV = nist.HARTREE2EV
element, potential_path = sys.argv[1:3]
small_core = sys.argv[3:] == ["small-core"]
replaced = replaced_potentials(potential_path)


def atom_calculation(variant, method):
    basis, potential = basis_and_potential(element, variant)
    if potential is not None:
        potential = replaced.get(element, potential)
    mol = gto.M(atom=element, basis={element: basis}, pseudo=None if potential is None else {element: potential},
                spin=GROUND_STATE_SPIN[element], verbose=0, max_memory=16000)
    mf = dft.UKS(mol) if method == "PBE" else scf.UHF(mol)
    if method == "PBE":
        mf.xc, mf.grids.level = "pbe", 4
    if potential is None:
        mf = mf.sfx2c1e()
    mf.max_cycle = 300
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    c, e, occ = mf.mo_coeff[0], mf.mo_energy[0], mf.mo_occ[0]
    f_ao = np.repeat([mol.bas_angular(i) for i in range(mol.nbas)], np.diff(mol.ao_loc_nr())) == 3
    f_weight = np.einsum("mi,mi->i", c[f_ao], (mf.get_ovlp() @ c)[f_ao])
    f_orbitals = e[f_weight > 0.5]
    # small core, all-electron atom: lowest occupied orbital above the core the small-core potential removes
    n_core = (elements.charge(element) - sum(replaced[element][0])) // 2 if small_core and potential is None else 0
    return mf.e_tot, np.sort(e[occ > 0])[n_core], f_orbitals.min() if len(f_orbitals) else np.nan, mf.converged


for method in ("HF", "PBE"):
    variants = ("sel_comb", "ref_comb") if small_core else ("qzs", "sel_comb", "ref_comb")
    results = {variant: atom_calculation(variant, method) for variant in variants}
    for variant, (energy, lowest_occupied, lowest_f, converged) in results.items():
        print(f"{element} {method:3s} {variant:8s} E {energy:18.8f} Ha  lowest occupied {lowest_occupied * HARTREE_EV:9.2f} eV"
              f"  lowest f {lowest_f * HARTREE_EV:9.2f} eV  converged {int(converged)}", flush=True)
    (e_big, low_big, f_big, _) = results["sel_comb"]
    f_gap = (f_big - results["ref_comb"][2]) * HARTREE_EV
    if small_core:
        shell_gap = (low_big - results["ref_comb"][1]) * HARTREE_EV
        ghost = (method == "HF" and shell_gap < -1.0) or (element not in CORE_F and f_big < 0 < results["ref_comb"][2])
        print(f"{element} {method:3s} lowest occupied pseudo - all-electron same shell {shell_gap:8.3f} eV  lowest f pseudo - "
              f"all-electron {f_gap:8.3f} eV  {'GHOST' if ghost else 'ok'}", flush=True)
        continue
    (e_small, low_small, _, _) = results["qzs"]
    ghost = (e_big - e_small < -0.05 or abs(low_big - low_small) * HARTREE_EV > 1.0
             or (element not in CORE_F and f_gap < -1.0))
    print(f"{element} {method:3s} E(sel_comb) - E(qzs) {(e_big - e_small) * 1000:10.3f} mHa  lowest occupied shift "
          f"{(low_big - low_small) * HARTREE_EV:7.3f} eV  lowest f pseudo - all-electron {f_gap:8.3f} eV  "
          f"{'GHOST' if ghost else 'ok'}", flush=True)
