#!/usr/bin/env python3
"""Self-consistent Hartree-Fock of the diatomic molecules of 0084 (run in the 0140 run folder, next to the copies of
0084 exact_rpa_curve.py, molecules.txt, gth-hf-rev.dat, BASIS_ccGRB_UZH). A Hartree-Fock pseudopotential is tested in the
method it is made for: sel_comb (the QZ-RPA potentials, H-Be all-electron, in the common basis = dyall-cv4z plus the
ccGRB-Q primitives) against ref_comb (all-electron, sfX2C1e, same basis).

A potential file (CP2K format, entries '<element> <name>') replaces the potentials of the elements it contains.
RHF for closed shells, UHF otherwise. The state: lowest of the minao, atom and huckel start guesses (open p, d shells
give several UHF solutions), followed to a stable minimum (stability analysis) for curves and for slopes without a start
density; its Lambda^2 per spin, <sum_occ L_z^2> = tr(P_sigma S M^2) (integer for pure sigma, pi,
delta occupations), is printed so that the all-electron and the pseudopotential states can be compared.

Usage:
  hf_molecule.py curve <molecule> <variant> [<potential file> <tag>]
      E_HF at r = (1 + 0.02 k) r_PBE, k = -3..3, extended while the lowest energy is at an end (as 0084
      exact_rpa_curve.py); each point is the lower of the solutions from the density of its neighbour nearer k = 0 and
      from the fresh start guesses, each followed to a stable minimum. Then every point is restarted from the density of
      each neighbour (two UHF states, also where Lambda^2 only drifts) and keeps the lower solution, repeated for the
      neighbours of every point that improves, and the scan is extended again.
      Output exact/<molecule>_<variant>[_<tag>].hf: r (A), E_HF (Ha), wall time (s), Lambda^2 alpha, beta; header with
      Lambda^2 at k = 0. The densities of all points go to exact/<molecule>_<variant>[_<tag>].dm.npz; an existing curve is
      continued from its points (a point whose neighbour has no saved density, i.e. from a curve written before 28 Nov
      2026 22:00, starts from the fresh start guesses only).
  hf_molecule.py stability <molecule> <variant> [<potential file> <tag>]
      E_HF of the lowest point of exact/<molecule>_<variant>[_<tag>].hf against the stable minimum (stability analysis)
      from the fresh start guesses: is the curve on the HF ground state?
  hf_molecule.py slope <molecule> <r (A)> <potential file|none> <density in|none> <density out|none>
      E_HF (Ha) of sel_comb at r - DELTA and r + DELTA, printed as one line 'E_minus E_plus L2_alpha L2_beta converged';
      start from the densities of <density in> (same basis), else the minus point from the lowest of the three guesses
      and the plus point from the minus point; with <density out> both are followed to a stable minimum and saved.
"""
import os
import sys
import time

import numpy as np
from pyscf import gto, scf
from pyscf.pbc.gto import pseudo as pbc_pseudo

from exact_rpa_curve import (MAX_STEPS, N_SIDE, RELATIVISTIC_VARIANTS, SCALE_STEP, basis_and_potential,
                             bound_molecules, m_squared)

DELTA = 0.005  # A, half step of the central difference of dE_HF/dr
MAX_MEMORY = int(os.environ.get("MAX_MEMORY_MB", "8000"))


def replaced_potentials(path):
    """element -> PySCF potential of every entry of a CP2K potential file."""
    if path in (None, "none"):
        return {}
    blocks, current = {}, None
    for line in open(path):
        if line.strip() and line.split()[0].isalpha() and not line.lstrip().startswith("#"):
            current = line.split()[0]
            blocks[current] = [line]
        elif current and line.strip() and not line.lstrip().startswith("#"):
            blocks[current].append(line)
    return {element: pbc_pseudo.parse("".join(lines)) for element, lines in blocks.items()}


def molecule(name, r, variant, replaced):
    atom_a, atom_b, r_pbe, charge, two_s = bound_molecules()[name]
    basis, potential = {}, {}
    for element in {atom_a, atom_b}:
        basis[element], pp = basis_and_potential(element, variant)
        if pp is not None:
            potential[element] = replaced.get(element, pp)
    return gto.M(atom=[[atom_a, (0, 0, 0)], [atom_b, (0, 0, r)]], basis=basis, pseudo=potential or None, charge=charge,
                 spin=two_s, verbose=0, max_memory=MAX_MEMORY)


def hartree_fock(mol, relativistic, dm0=None, stable=False):
    """Converged RHF/UHF; from dm0 if given, else the lowest of the minao, atom and huckel guesses. stable: each solution
    follows its internal instabilities (PySCF stability analysis) to a minimum of E_HF in orbital space before the lowest is
    taken (open-shell oxides and TaLi have several UHF solutions; the lowest unstable one can lead to a higher stable
    minimum than another start: BiO 27 Nov 2026)."""
    solutions = []
    for guess in ([None] if dm0 is not None else ["minao", "atom", "huckel"]):
        mf = scf.RHF(mol) if mol.spin == 0 else scf.UHF(mol)
        if relativistic:
            mf = mf.sfx2c1e()
        mf.max_cycle, mf.conv_tol = 300, 1e-10
        if guess:
            mf.init_guess = guess
        mf.kernel(dm0=dm0)
        if not mf.converged:
            mf = mf.newton()
            mf.kernel(dm0=mf.make_rdm1())
        for _ in range(10 if stable else 0):
            mo, _, internal_stable, _ = mf.stability(return_status=True)
            if internal_stable:
                break
            mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))
        solutions.append(mf)
    return min(solutions, key=lambda mf: mf.e_tot)


def lambda_squared(mol, mf):
    """<sum over occupied orbitals of L_z^2> per spin (RHF: the same for both)."""
    weight = mol.intor("int1e_ovlp") * m_squared(mol)[None, :]
    dm = mf.make_rdm1()
    dm = dm / 2 if dm.ndim == 2 else dm
    return [float(np.einsum("ij,ji->", d, weight)) for d in (dm if dm.ndim == 3 else [dm, dm])]


def curve_minimum(path):
    """r_e (A) and E''(r_e) (Ha/A^2) of a curve exact/<molecule>_<variant>.hf: polynomial (degree 4, fewer for fewer points)
    through 7 consecutive points around the lowest one (3 on each side where possible) that lie on its state (Lambda^2
    of both spins changes by less than 0.3 between neighbouring points; curves without Lambda^2 columns count as one
    state), so that a crossing to another UHF solution at the end of the curve does not enter the fit. None if the
    lowest point is at an end of its state's points."""
    rows = np.array([[float(x) for x in line.split()[:2] + (line.split()[3:5] if len(line.split()) >= 5 else ["0", "0"])]
                     for line in open(path) if not line.startswith("#") and line.strip()])
    rows = rows[np.argsort(rows[:, 0])]
    lowest = int(np.argmin(rows[:, 1]))
    # neighbouring points on one state: Lambda^2 changes smoothly (TaO 0.025 per point from s-d mixing); another UHF
    # solution changes the pi/delta occupation by about 1
    step = np.all(np.abs(np.diff(rows[:, 2:], axis=0)) < 0.3, axis=1)
    start, end = lowest, lowest  # the contiguous points on the state of the lowest point
    while start > 0 and step[start - 1]:
        start -= 1
    while end < len(rows) - 1 and step[end]:
        end += 1
    first = max(min(max(lowest - 3, start), end - 6), start)
    last = min(first + 6, end)
    r, e = rows[first:last + 1, 0], rows[first:last + 1, 1]
    if lowest in (start, end) or len(r) < 4:
        return None
    c = np.polyfit(r, e, min(4, len(r) - 2))
    roots = [x.real for x in np.roots(np.polyder(c)) if abs(x.imag) < 1e-9 and r.min() < x.real < r.max()]
    if not roots:
        return None
    root = min(roots, key=lambda x: np.polyval(c, x))
    return root, np.polyval(np.polyder(c, 2), root)


if __name__ == "__main__" and sys.argv[1] == "curve":
    name, variant = sys.argv[2:4]
    replaced = replaced_potentials(sys.argv[4] if len(sys.argv) > 4 else None)
    tag = f"_{sys.argv[5]}" if len(sys.argv) > 5 else ""
    r_pbe, relativistic = bound_molecules()[name][2], variant in RELATIVISTIC_VARIANTS
    energies, densities, lines, header = {}, {}, {}, ""
    os.makedirs("exact", exist_ok=True)
    path, saved = f"exact/{name}_{variant}{tag}.hf", f"exact/{name}_{variant}{tag}.dm.npz"
    if os.path.exists(path):  # continue an interrupted curve (job time limit)
        stored = np.load(saved) if os.path.exists(saved) else {}
        for line in open(path):
            if line.startswith("# Lambda^2"):
                header = line
            elif not line.startswith("#") and line.strip():
                k = round((float(line.split()[0]) / r_pbe - 1) / SCALE_STEP)
                lines[k], energies[k] = line.rstrip("\n"), float(line.split()[1])
                if f"k{k}" in stored:
                    densities[k] = stored[f"k{k}"]

    def hf_point(k, start_density=None):
        """New point k; with start_density: point k again from that density, kept only if lower. True if stored."""
        global header
        start = time.time()
        mol = molecule(name, (1 + SCALE_STEP * k) * r_pbe, variant, replaced)
        if start_density is None:
            # the lower of the neighbour's solution and the fresh starts, each followed to a stable minimum: two UHF
            # states can cross along the curve (SbO with the published potential: from 1.91 A on a state 8.8 mHa below
            # the one the neighbours lead to, 28 Nov 2026)
            candidates, neighbour = [hartree_fock(mol, relativistic, stable=True)], k - (k > 0) + (k < 0)
            if k != 0 and neighbour in densities:
                candidates.append(hartree_fock(mol, relativistic, densities[neighbour], stable=True))
            mf = min(candidates, key=lambda mf: mf.e_tot)
        else:
            mf = hartree_fock(mol, relativistic, start_density, stable=True)
            if mf.e_tot > energies[k] - 1e-6:
                return False
        if k == 0:
            header = "# Lambda^2 alpha, beta at k = 0: " + " ".join(f"{x:.4f}" for x in lambda_squared(mol, mf)) + "\n"
        densities[k], energies[k] = mf.make_rdm1(), mf.e_tot
        lines[k] = (f"{mol.atom_coord(1)[2] * 0.52917721092:8.5f} {mf.e_tot:20.10f} {time.time() - start:8.1f} " +
                    " ".join(f"{x:8.4f}" for x in lambda_squared(mol, mf)) + ("" if mf.converged else "  SCF NOT CONVERGED"))
        np.savez(saved, **{f"k{m}": density for m, density in densities.items()})
        with open(path, "w") as out:
            out.write(f"# {'RHF' if mol.spin == 0 else 'UHF'}{', sfX2C1e' if relativistic else ''}\n" + header +
                      "# r (A)   E_HF (Ha)   wall time (s)   Lambda^2 alpha, beta\n" + "\n".join(lines[m] for m in sorted(lines)) + "\n")
        return True

    def extend_scan():
        while True:
            k_low = min(energies, key=energies.get)
            if k_low == min(energies) and k_low > -MAX_STEPS:
                hf_point(k_low - 1)
            elif k_low == max(energies) and k_low < MAX_STEPS:
                hf_point(k_low + 1)
            else:
                break

    for k in sorted(range(-N_SIDE, N_SIDE + 1), key=abs):
        if k not in energies:
            hf_point(k)
    extend_scan()
    # a fresh start can land on the higher of two UHF states and its neighbours follow it (SnC all-electron: from k = -2
    # on 12 mHa above the state k = -3 found; CsO rev2: the state of k >= 1 untested at k <= 0; 29 Nov 2026). Every point
    # is restarted from the density of each neighbour, also without a Lambda^2 jump (SbS rev2: Lambda^2 drifts by 0.008
    # per point onto another state, SbO q_small: one point 0.026 off; 29 Nov 2026), again whenever that neighbour changes.
    tried = set()
    improved = True
    while improved:
        improved = False
        for k in sorted(energies):
            for m in (k - 1, k + 1):
                if m in densities and (k, m, energies[m]) not in tried:
                    tried.add((k, m, energies[m]))
                    improved |= hf_point(k, densities[m])
        extend_scan()

if __name__ == "__main__" and sys.argv[1] == "stability":
    # the lowest point of exact/<molecule>_<variant>[_<tag>].hf against the stable minimum from the fresh start guesses
    name, variant = sys.argv[2:4]
    replaced = replaced_potentials(sys.argv[4] if len(sys.argv) > 4 else None)
    tag = f"_{sys.argv[5]}" if len(sys.argv) > 5 else ""
    relativistic = variant in RELATIVISTIC_VARIANTS
    lines = open(f"exact/{name}_{variant}{tag}.hf").readlines()
    rows = np.array([[float(x) for x in line.split()[:2]] for line in lines if not line.startswith("#") and line.strip()])
    r_low, e_curve = rows[np.argmin(rows[:, 1])]
    mol = molecule(name, r_low, variant, replaced)
    mf = hartree_fock(mol, relativistic, stable=True)
    print(f"{name} {variant} E_curve {e_curve:.10f} E_stable {mf.e_tot:.10f} difference {(mf.e_tot - e_curve) * 1000:+.4f} mHa "
          f"Lambda^2 curve {lines[1].split(':')[1].strip()} stable " + " ".join(f"{x:.4f}" for x in lambda_squared(mol, mf)))

if __name__ == "__main__" and sys.argv[1] == "slope":
    name, r, potential_file, density_in, density_out = sys.argv[2], float(sys.argv[3]), *sys.argv[4:7]
    replaced = replaced_potentials(potential_file)
    starts = np.load(density_in) if density_in != "none" else None
    result, converged, saved = [], True, {}
    for side, r_point in (("minus", r - DELTA), ("plus", r + DELTA)):
        mol = molecule(name, r_point, "sel_comb", replaced)
        # without start densities the plus point starts from the minus point: both on the same UHF solution; fresh starts
        # and slopes whose densities are saved (an iteration of the refit, the start of its Jacobian) are followed to a
        # stable minimum (without it, SbO lands 43 mHa above the stable state, 28 Nov 2026)
        start = starts[side] if starts is not None else saved.get("minus")
        mf = hartree_fock(mol, False, start, stable=starts is None or density_out != "none")
        result.append(mf.e_tot)
        converged &= bool(mf.converged)
        saved[side] = mf.make_rdm1()
    if density_out != "none":
        np.savez(density_out, **saved)
    print(f"{result[0]:.12f} {result[1]:.12f} " + " ".join(f"{x:.4f}" for x in lambda_squared(mol, mf)) +
          f" {converged}")
