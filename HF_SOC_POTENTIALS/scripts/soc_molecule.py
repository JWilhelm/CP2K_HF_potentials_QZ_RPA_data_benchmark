#!/usr/bin/env python3
"""Spin-orbit test of the fitted k_ij in molecules: HF bond length r_e of closed-shell heavy diatomics with and without
spin-orbit coupling, pseudopotential against all-electron.

  AE SO     two-component X2C-1e spinor HF (PySCF x2c.UHF), Gaussian nuclei, uncontracted dyall_v3z (as soc_atom.py)
  AE SF     spin-free X2C-1e HF, same basis
  PP fit    GHF with T + V_GTH + V_SO, k_ij of soc_fit/<el>/result.json (k_fit)
  PP HGH    same with the k_ij borrowed from the HGH potential (k_prior)
  PP k=0    same without V_SO (= the scalar GTH-HF potential)
  PP fit p  fitted k_ij of the p channel only (k_d = 0): tests the d channel fitted to empty d shells of p-block elements
The pseudopotential basis is the even-tempered basis of the fit (soc_atom.even_tempered_basis, 0.03-100 bohr^-2, ratio 2),
with angular momenta up to max(projector channels, occupied l) + 1 for polarisation.

V_SO on a centre C (Hartwigsen, Goedecker, Hutter, PRB 58, 3641, Eq. 19): sum_l sum_ij k_ij sum_mm' |p_i^lm> <lm|L.S|lm'>
<p_j^lm'|, with the normalised HGH projectors p_i^lm = N r^(l+2(i-1)) exp(-r^2/(2 r_l^2)) Y_lm. <AO|p_i^lm> comes from
<AO| r_C^(2(i-1)) |g_lm> with the normalised Gaussian g_lm of exponent 1/(2 r_l^2) on C (int1e_ovlp, int1e_r2, int1e_r4
with origin C) divided by the norm of r^(2(i-1)) g; L in the real-harmonic basis of g is -i <g|r x nabla|g> (int1e_cg_irxp, origin C).
Check before any molecule: the closed-shell atoms Xe (5p) and Rn (6p) in this GHF must give the splittings of
soc_atom.PseudoAtom with the same k (soc_fit result.json, configuration ref).

r_e: energies on a grid of spacing 0.03 A around a start value, extended until the lowest point is an inner point, then a
quartic fit through the five points around the minimum. PP k=0 runs first, starting from the sum of the covalent radii of
PySCF (Cordero et al., Dalton Trans. 2008, 2832); every other method starts from its r_e.

Usage: soc_molecule.py check | <molecule, e.g. I2 or PbO> ; writes soc_molecule/<molecule>.json
"""
import json
import os
import re
import sys
import time
from math import gamma, sqrt

import numpy as np
from pyscf import gto, scf
from pyscf.data import elements as pyscf_elements, radii
from pyscf.gto import pp_int
from pyscf.x2c import x2c

from gth_pyscf import pyscf_potential
from soc_atom import even_tempered_basis
from uzh_check import potential_name

BOHR = 0.52917721
HA_MEV = 27211.386


def atoms_of(molecule):
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", molecule)
    out = [el for el, n in parts for _ in range(int(n or 1))]
    assert len(out) == 2, molecule
    return out


def fitted_k(element, which):
    r = json.load(open(f"soc_fit/{element}/result.json"))
    return {int(l): np.array(m) for l, m in r[which].items()}


# pseudopotential molecule with V_SO
# ---------------------------------------------------------------------------------------------------------------------
def projector_overlaps(mol, centre, l, r_l, n_proj):
    """[<AO|p_i^lm>] (nao x (2l+1)) for i = 1..n_proj, and the matrix L (3 x (2l+1) x (2l+1)) in the same m order."""
    a = 1.0 / (2.0 * r_l ** 2)
    aux = gto.M(atom=[["X", (0.0, 0.0, 0.0)]], basis={"X": [[l, [a, 1.0]]]}, verbose=0)
    assert np.allclose(aux.intor("int1e_ovlp"), np.eye(2 * l + 1), atol=1e-10)
    lmat = -1j * aux.intor("int1e_cg_irxp", comp=3)
    aux_c = gto.M(atom=[["X", centre]], basis={"X": [[l, [a, 1.0]]]}, unit="Bohr", verbose=0)
    out = []
    with mol.with_common_orig(centre):
        for i in range(n_proj):
            k = i  # p_i ~ r^(2k) g
            raw = gto.intor_cross(["int1e_ovlp", "int1e_r2", "int1e_r4"][k], mol, aux_c)
            norm = sqrt(gamma(l + 1.5 + 2 * k) / gamma(l + 1.5)) / (2 * a) ** k
            out.append(raw / norm)
    return out, lmat


def so_matrix(mol, k_by_element, pseudos):
    """V_SO in the spin-orbital basis (alpha block first), shape (2 nao, 2 nao); pseudos: {element: PySCF GTH list}."""
    nao = mol.nao
    v = np.zeros((2 * nao, 2 * nao), dtype=complex)
    for ia in range(mol.natm):
        element = mol.atom_pure_symbol(ia)
        pseudo = pseudos[element]
        for l, k in k_by_element[element].items():
            r_l, n_proj = pseudo[5 + l][0], pseudo[5 + l][1]
            proj, lmat = projector_overlaps(mol, mol.atom_coord(ia), l, r_l, n_proj)
            lx, ly, lz = lmat
            blocks = {(0, 0): lz / 2, (1, 1): -lz / 2, (0, 1): (lx - 1j * ly) / 2, (1, 0): (lx + 1j * ly) / 2}
            for i in range(n_proj):
                for j in range(n_proj):
                    if k[i, j] == 0.0:
                        continue
                    for (s, t), b in blocks.items():
                        v[s * nao:(s + 1) * nao, t * nao:(t + 1) * nao] += k[i, j] * proj[i] @ b @ proj[j].T
    return v


def pseudo_mol(elements, distance_bohr, charge=0, exponents=(0.03, 100.0, 2.0), l_extra=1):
    """exponents, l_extra: even-tempered basis (smallest, largest, ratio) up to l = max(projector channels, 1) + l_extra."""
    pseudos = {el: pyscf_potential("HF_POTENTIALS", el, potential_name(el))[0] for el in set(elements)}
    basis = {}
    for el, p in pseudos.items():
        lmax = min(max(p[4] - 1, 1) + l_extra, 2 + l_extra)
        basis[el] = even_tempered_basis(lmax, *exponents)
    coords = [(0.0, 0.0, 0.0), (0.0, 0.0, distance_bohr)][:len(elements)]
    nval = sum(sum(pseudos[el][0]) for el in elements) - charge
    return gto.M(atom=[[el, c] for el, c in zip(elements, coords)], basis=basis, pseudo=pseudos, unit="Bohr",
                 charge=charge, spin=int(nval) % 2, verbose=0, max_memory=20000), pseudos


def pseudo_ghf(mol_and_pseudos, k_by_element, dm0=None):
    mol, pseudos = mol_and_pseudos
    h = mol.intor("int1e_kin") + pp_int.get_gth_pp(mol)
    hcore = np.kron(np.eye(2), h).astype(complex) + so_matrix(mol, k_by_element, pseudos)
    mf = scf.GHF(mol)
    mf.get_hcore = lambda *args, **kwargs: hcore
    mf.conv_tol, mf.max_cycle = 1e-10, 300
    if dm0 is None:
        rhf = scf.RHF(mol)
        rhf.get_hcore = lambda *args, **kwargs: h
        rhf.kernel()
        dm0 = np.kron(np.eye(2), rhf.make_rdm1() / 2).astype(complex)
    mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError(f"pseudo GHF {mol.atom} not converged")
    return mf


# all-electron molecule
# ---------------------------------------------------------------------------------------------------------------------
def all_electron(elements, distance_bohr, spin_orbit, dm0=None):
    basis = {el: gto.uncontract(gto.basis.load("dyall_v3z", el)) for el in set(elements)}
    mol = gto.M(atom=[[el, (0.0, 0.0, z)] for el, z in zip(elements, (0.0, distance_bohr))], basis=basis, unit="Bohr",
                nucmod={el: "G" for el in set(elements)}, verbose=0, max_memory=40000)
    mf = x2c.UHF(mol) if spin_orbit else scf.RHF(mol).sfx2c1e()
    mf.conv_tol, mf.max_cycle = 1e-10, 300
    if not spin_orbit:
        mf.diis_space = 12
    mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError(f"AE {'X2C' if spin_orbit else 'sfX2C'} {elements} {distance_bohr} not converged")
    return mf


# ---------------------------------------------------------------------------------------------------------------------
def check():
    """Closed-shell atoms: GHF with V_SO from projector overlaps against soc_atom.PseudoAtom (soc_fit ref splitting)."""
    from soc_atom import PseudoAtom
    from soc_fit import configurations, n_start, to_string
    for el, n, l in (("Xe", 5, 1), ("Rn", 6, 1)):
        k = fitted_k(el, "k_fit")
        pseudo = pyscf_potential("HF_POTENTIALS", el, potential_name(el))[0]
        core, sets = configurations(el)
        start = n_start(core)
        atom = PseudoAtom(el, pseudo, to_string(sets["ref"], start), start)
        eps = atom.solve(k)
        ref = (eps[(n, l, 2 * l + 1)] - eps[(n, l, 2 * l - 1)]) * HA_MEV
        mol = gto.M(atom=[[el, (0, 0, 0)]], basis={el: atom.mol._basis[el]}, pseudo={el: pseudo}, verbose=0)
        mf = pseudo_ghf((mol, {el: pseudo}), {el: k})
        e = np.sort(mf.mo_energy[mf.mo_occ > 0])
        # the occupied shell nl: the 2(2l+1) highest occupied spinors split into 2l (j=l-1/2) and 2l+2 (j=l+1/2)
        shell = e[-2 * (2 * l + 1):]
        lower, upper = shell[:2 * l], shell[2 * l:]
        ghf = (upper.mean() - lower.mean()) * HA_MEV
        print(f"{el} {n}{'spdf'[l]}: GHF projector V_SO {ghf:.3f} meV, PseudoAtom {ref:.3f} meV, "
              f"spread within j {np.ptp(lower) * HA_MEV:.2e}/{np.ptp(upper) * HA_MEV:.2e} meV", flush=True)


def scan(molecule):
    elements = atoms_of(molecule)
    os.makedirs("soc_molecule", exist_ok=True)
    path = f"soc_molecule/{molecule}.json"
    result = json.load(open(path)) if os.path.exists(path) else {}
    k = {which: {el: fitted_k(el, which) for el in set(elements)} for which in ("k_fit", "k_prior")}
    k["k0"] = {el: {} for el in set(elements)}
    k["k_fit_p"] = {el: {l: m for l, m in k["k_fit"][el].items() if l == 1} for el in set(elements)}
    methods = {"PP_k0": lambda d, dm: pseudo_ghf(pseudo_mol(elements, d), k["k0"], dm),
               "AE_SO": lambda d, dm: all_electron(elements, d, True, dm),
               "AE_SF": lambda d, dm: all_electron(elements, d, False, dm),
               "PP_fit": lambda d, dm: pseudo_ghf(pseudo_mol(elements, d), k["k_fit"], dm),
               "PP_HGH": lambda d, dm: pseudo_ghf(pseudo_mol(elements, d), k["k_prior"], dm),
               "PP_fit_p": lambda d, dm: pseudo_ghf(pseudo_mol(elements, d), k["k_fit_p"], dm)}
    r0 = round(sum(radii.COVALENT[pyscf_elements.charge(el)] for el in elements) * BOHR, 2)
    step = 0.03
    for name, run in methods.items():
        curve = {float(r): e for r, e in result.get(name, {}).get("points", {}).items()}
        dm = None

        def point(r):
            nonlocal dm
            if r not in curve:
                t = time.time()
                mf = run(r / BOHR, dm)
                dm = mf.make_rdm1()
                curve[r] = mf.e_tot
                print(f"{molecule} {name} r {r:.3f} A E {mf.e_tot:.10f} ({time.time() - t:.0f} s)", flush=True)
                result[name] = {"points": {f"{x:.3f}": y for x, y in sorted(curve.items())}}
                json.dump(result, open(path, "w"), indent=1)

        for r in (r0 - step, r0, r0 + step):
            point(round(r, 3))
        while True:
            rs = sorted(curve)
            rmin = min(curve, key=curve.get)
            if rmin == rs[0]:
                point(round(rmin - step, 3))
            elif rmin == rs[-1]:
                point(round(rmin + step, 3))
            else:
                break
        rmin = min(curve, key=curve.get)
        for i in range(-2, 3):  # cached points of an earlier scan may lie on a shifted grid
            point(round(rmin + i * step, 3))
        xs = np.array([round(rmin + i * step, 3) for i in range(-2, 3)])
        ys = np.array([curve[x] for x in xs])
        c = np.polyfit(xs - rmin, ys, 4)
        roots = [r.real for r in np.roots(np.polyder(c)) if abs(r.imag) < 1e-12 and abs(r.real) < 2 * step]
        r_e = rmin + min(roots, key=lambda r: np.polyval(c, r))
        result[name]["r_e"] = r_e
        json.dump(result, open(path, "w"), indent=1)
        print(f"{molecule} {name} r_e {r_e:.4f} A", flush=True)
        r0 = round(result["PP_k0"]["r_e"], 2)


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else scan(sys.argv[1])
