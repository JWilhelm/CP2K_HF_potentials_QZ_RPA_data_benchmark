#!/usr/bin/env python3
"""Spin-orbit splittings of free atoms: all-electron X2C spinor Hartree-Fock against a GTH pseudopotential with SOC term.

All-electron reference: two-component X2C-1e spinor Hartree-Fock (PySCF x2c.UHF), Gaussian nucleus, uncontracted Dyall
basis. (Four-component PySCF DHF in this basis gave unphysical valence levels: Rn occupied 6p at -1.99 Ha without
splitting, Xe 5p 0.1 Ha too high; X2C-1e gives Rn 6p -0.544/-0.383 Ha as numerical Dirac-Fock, -0.541/-0.384.)
Pseudopotential atom: two-component spinor Hartree-Fock (PySCF x2c.UHF machinery, j-adapted spinor basis) with the
one-electron Hamiltonian T + V_GTH + V_SO, without any X2C transformation, where
    V_SO = sum_l sum_ij sum_m |p_i^lm> k_ij^l L.S <p_j^lm|      (Hartwigsen, Goedecker, Hutter, PRB 58, 3641, Eq. 19).
On a spinor basis function of angular momentum l and total angular momentum j, L.S has the eigenvalue
c_lj = [j(j+1) - l(l+1) - 3/4]/2 (l/2 for j = l+1/2, -(l+1)/2 for j = l-1/2), and the scalar projector
sum_m |p_i^lm><p_j^lm| conserves l and j, so V_SO in the spinor basis is the scalar projector matrix with h_ij -> k_ij,
transformed to the spinor basis, times c_lj.

Occupations: spherical average over the open shell. A shell nl with occupation N gets N/(2(2l+1)) electrons in every
spinor of both j = l +- 1/2 (same rule all-electron and pseudopotential), so both densities are spherical and the
splittings eps(n l j=l+1/2) - eps(n l j=l-1/2) are compared for the same occupations.
Orbitals are assigned to (l, j) by the spinor-basis labels and counted from the lowest orbital of each (l, j): n = l + 1
+ index all-electron, n = (lowest valence n of l) + index for the pseudopotential.
"""
import re

import numpy as np
from pyscf import gto
from pyscf.x2c import x2c
from pyscf.x2c import dft as x2c_dft
from pyscf.gto import pp_int

L_LETTERS = "spdfghi"
LABEL = re.compile(r"(\d+)([spdfghi])(\d+)/2")


def lj_of_spinor_ao(mol):
    """(l, 2j) of every spinor basis function."""
    out = []
    for label in mol.spinor_labels():
        _, letter, twoj = LABEL.search(label).groups()
        out.append((L_LETTERS.index(letter), int(twoj)))
    return np.array(out)


def c_lj(l, twoj):
    j = twoj / 2
    return 0.5 * (j * (j + 1) - l * (l + 1) - 0.75)


def spherical_fock(mf, lj):
    """Fock matrix of mf with the elements between spinor basis functions of different (l, j) set to zero (lj: (l, 2j) of
    every basis function, small components of a 4-component basis labelled like their large components). The exact
    spherical atom has no such elements; during the SCF of an open d shell with fractional occupations a slightly
    non-spherical density mixes 6s and 5d (Ir 5d7, V 3d3), the classification by l flips and the SCF oscillates."""
    same = (lj[:, None, 0] == lj[None, :, 0]) & (lj[:, None, 1] == lj[None, :, 1])
    get_fock = mf.get_fock
    mf.get_fock = lambda *args, **kwargs: get_fock(*args, **kwargs) * same


def shell_occupations(config):
    """'5d10 6s2 6p2' -> {(5, 2): 10, (6, 0): 2, (6, 1): 2} (fractional occupations allowed)."""
    occ = {}
    for token in config.split():
        n, letter, number = re.fullmatch(r"(\d+)([spdfg])([\d.]+)", token).groups()
        occ[(int(n), L_LETTERS.index(letter))] = float(number)
    return occ


def occupations_by_lj(mol, mo_energy, mo_coeff, overlap, shells, n_lowest):
    """Occupation of every orbital and its shell: each orbital is classified by its l weight; n is counted within l from
    n_lowest[l] (a shell n l has 2(2l + 1) spinors, both j; every spinor of it gets N/(2(2l + 1))). The assignment keeps the
    weights of the orbital on j = l - 1/2 and j = l + 1/2, because at k = 0 the eigensolver mixes the degenerate j of a shell.
    Needs |eps(n l j) - eps(n l j')| below the gap to n + 1."""
    lj = lj_of_spinor_ao(mol)
    nlarge = len(lj)
    c = mo_coeff[:nlarge]
    weight = (c.conj() * (overlap[:nlarge, :nlarge] @ c)).real
    lvalues = sorted(set(lj[:, 0]))
    l_of = [lvalues[np.argmax([weight[lj[:, 0] == l, i].sum() for l in lvalues])] for i in range(c.shape[1])]
    occ = np.zeros(len(mo_energy))
    assignment = {}
    for l in lvalues:
        idx = [i for i in np.argsort(mo_energy) if l_of[i] == l]
        for count, i in enumerate(idx):
            n = n_lowest[l] + count // (2 * (2 * l + 1))
            assignment[i] = (n, l, {tj: weight[(lj[:, 0] == l) & (lj[:, 1] == tj), i].sum() for tj in (2 * l - 1, 2 * l + 1)
                                    if tj > 0})
            if (n, l) in shells:
                occ[i] = shells[(n, l)] / (2 * (2 * l + 1))
    if abs(occ.sum() - sum(shells.values())) > 1e-8:
        raise RuntimeError(f"occupations sum to {occ.sum()}, configuration has {sum(shells.values())} electrons")
    return occ, assignment


def eigenvalues_by_nlj(mo_energy, assignment, shells, nmax_extra=0):
    """{(n, l, 2j): eps} for the occupied shells (and nmax_extra shells above the highest occupied n of each l): eps of a j
    is the mean of the shell's orbital energies weighted by their j weight (= the eigenvalue of a pure-j orbital; the common
    eigenvalue when the j are degenerate and mixed)."""
    nmax = {}
    for n, l in shells:
        nmax[l] = max(nmax.get(l, 0), n)
    sums = {}
    for i, (n, l, jw) in assignment.items():
        if l in nmax and n <= nmax[l] + nmax_extra:
            for tj, w in jw.items():
                s = sums.setdefault((n, l, tj), [0.0, 0.0])
                s[0] += w * mo_energy[i]
                s[1] += w
    return {key: s[0] / s[1] for key, s in sums.items()}


def barycentres(eps, n_first):
    """{(n, l): (2j+1)-weighted mean eigenvalue} of the shells with n >= n_first[l]."""
    sums = {}
    for (n, l, twoj), e in eps.items():
        if n >= n_first[l]:
            s = sums.setdefault((n, l), [0.0, 0.0])
            s[0] += (twoj + 1) * e
            s[1] += twoj + 1
    return {key: s[0] / s[1] for key, s in sums.items()}


def splittings(eps):
    """{(n, l): eps(j = l + 1/2) - eps(j = l - 1/2)} in Ha."""
    out = {}
    for (n, l, tj), e in eps.items():
        if l > 0 and tj == 2 * l + 1 and (n, l, 2 * l - 1) in eps:
            out[(n, l)] = e - eps[(n, l, 2 * l - 1)]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# all-electron X2C-1e spinor Hartree-Fock
# ---------------------------------------------------------------------------------------------------------------------
def all_electron_x2c(element, core_and_valence, basis_name="dyall_v3z", xc=None, verbose=0, dm0=None, n_diffuse=0,
                     spin_free=False):
    """Spherically averaged two-component X2C-1e spinor HF (or KS with xc) of the free atom. core_and_valence: full
    configuration '1s2 2s2 ... 6p2'; dm0: start density (e.g. of the cation); n_diffuse: extra exponents per l below the
    smallest one of the basis (even-tempered, ratio of the two smallest); spin_free: X2C decoupling with p.V p in place of
    (sigma.p) V (sigma.p), i.e. without spin-orbit coupling. Returns (E, {(n, l, 2j): eps}, density)."""
    shells = shell_occupations(core_and_valence)
    nelec = sum(shells.values())
    basis = gto.uncontract(gto.basis.load(basis_name, element))
    for l in sorted({shell[0] for shell in basis}):
        exps = sorted(shell[1][0] for shell in basis if shell[0] == l)
        if len(exps) > 1:
            basis += [[l, [exps[0] * (exps[0] / exps[1]) ** (k + 1), 1.0]] for k in range(n_diffuse)]
    mol = gto.M(atom=[[element, (0, 0, 0)]], basis={element: basis}, nucmod={element: "G"},
                charge=int(round(gto.charge(element) - nelec)), spin=int(round(nelec)) % 2, verbose=verbose,
                max_memory=60000)
    if xc is None:
        mf = x2c.UHF(mol)
    else:
        mf = x2c_dft.UKS(mol)
        mf.xc = xc
        mf.grids.level = 6
    mf.conv_tol, mf.damp, mf.diis_start_cycle, mf.max_cycle = 1e-10, 0.5, 8, 600
    overlap = mf.get_ovlp()
    n_lowest = {l: l + 1 for l in range(5)}
    mf.get_occ = lambda mo_energy=None, mo_coeff=None: occupations_by_lj(
        mol, mo_energy, mo_coeff, overlap, shells, n_lowest)[0]
    spherical_fock(mf, lj_of_spinor_ao(mol))
    intor_symmetric = gto.Mole.intor_symmetric
    if spin_free:
        gto.Mole.intor_symmetric = lambda m, intor, *a, **k: intor_symmetric(
            m, "int1e_pnucp_spinor" if intor == "int1e_spnucsp_spinor" else intor, *a, **k)
    try:
        mf.kernel(dm0=dm0)
    finally:
        gto.Mole.intor_symmetric = intor_symmetric
    if not mf.converged:
        raise RuntimeError(f"X2C {element} {core_and_valence} not converged")
    _, assignment = occupations_by_lj(mol, mf.mo_energy, mf.mo_coeff, overlap, shells, n_lowest)
    return mf.e_tot, eigenvalues_by_nlj(mf.mo_energy, assignment, shells), mf.make_rdm1()


# ---------------------------------------------------------------------------------------------------------------------
# pseudopotential atom with SOC
# ---------------------------------------------------------------------------------------------------------------------
def even_tempered_basis(lmax, alpha_min=0.02, alpha_max=200.0, ratio=1.6):
    n = int(np.ceil(np.log(alpha_max / alpha_min) / np.log(ratio))) + 1
    return [[l] + [[alpha_min * ratio ** i, 1.0]] for l in range(lmax + 1) for i in range(n)]


def pseudo_with_channel_coefficients(pseudo, l, coefficients):
    """PySCF GTH potential (format of pbc.gto.pseudo.parse) with the h matrix of channel l replaced by coefficients
    (None: zero matrix); everything else unchanged."""
    out = list(pseudo)
    nchan = pseudo[4]
    r, n, h = pseudo[5 + l]
    out[5 + l] = (r, n, np.zeros((n, n)).tolist() if coefficients is None else np.asarray(coefficients).tolist())
    assert len(out) == 5 + nchan
    return out


def nonlocal_channel_matrix(mol_template, element, pseudo, l, coefficients):
    """sum_ij sum_m <AO|p_i^lm> coefficients_ij <p_j^lm|AO> in the spherical AO basis: the GTH matrix with channel l set to
    coefficients minus the same with channel l set to zero."""
    out = []
    for c in (coefficients, None):
        mol = mol_template.copy()
        mol.pseudo = {element: pseudo_with_channel_coefficients(pseudo, l, c)}
        mol.build(dump_input=False, parse_arg=False)
        out.append(pp_int.get_gth_pp(mol))
    return out[0] - out[1]


class PseudoAtom:
    """Spherically averaged spinor HF (or KS with xc) of a pseudo-atom with a GTH potential; V_SO is linear in k, so the
    spinor matrices of the unit coefficients of every channel l and pair i <= j are built once (so_basis) and any k is
    a sum of them. pseudo: PySCF GTH list (pbc pseudo.parse); valence: '5d10 6s2 6p2'; n_lowest: {l: principal quantum
    number of the lowest pseudo-orbital of l} (the first n outside the core)."""

    def __init__(self, element, pseudo, valence, n_lowest, exponents=(0.03, 100.0, 2.0), xc=None, verbose=0):
        self.shells = shell_occupations(valence)
        lmax_basis = max([l for _, l in self.shells] + [pseudo[4] - 1])  # occupied l and projector channels
        nelec = sum(self.shells.values())
        zion = sum(pseudo[0])
        self.mol = mol = gto.M(atom=[[element, (0, 0, 0)]], basis={element: even_tempered_basis(lmax_basis, *exponents)},
                               pseudo={element: pseudo}, charge=int(round(zion - nelec)),
                               spin=int(round(nelec)) % 2, verbose=verbose, max_memory=20000)
        ca, cb = mol.sph2spinor_coeff()
        to_spinor = lambda m: ca.conj().T @ m @ ca + cb.conj().T @ m @ cb
        self.h_scalar = to_spinor(mol.intor("int1e_kin") + pp_int.get_gth_pp(mol)).astype(complex)
        lj = lj_of_spinor_ao(mol)
        factor = np.array([c_lj(l, tj) for l, tj in lj])
        self.so_basis = {}
        for l in range(1, pseudo[4]):
            n = pseudo[5 + l][1]
            mask = (lj[:, 0] == l)
            for i in range(n):
                for j in range(i, n):
                    unit = np.zeros((n, n))
                    unit[i, j] = unit[j, i] = 1.0
                    m = to_spinor(nonlocal_channel_matrix(mol, element, pseudo, l, unit))
                    self.so_basis[(l, i, j)] = m * mask[:, None] * mask[None, :] * factor[None, :]
        self.xc, self.n_lowest, self.dm = xc, dict(n_lowest), None

    def hcore(self, k_by_l):
        h = self.h_scalar.copy()
        for (l, i, j), m in self.so_basis.items():
            if l in k_by_l:
                h += k_by_l[l][i, j] * m
        return h

    def solve(self, k_by_l):
        """{(n, l, 2j): eps} of the occupied shells; the SCF starts from the density of the previous solve."""
        mol = self.mol
        if self.xc is None:
            mf = x2c.UHF(mol)
        else:
            mf = x2c_dft.UKS(mol)
            mf.xc = self.xc
            mf.grids.level = 6
        h = self.hcore(k_by_l)
        mf.get_hcore = lambda *args, **kwargs: h  # T + V_GTH + V_SO, no X2C transformation
        # open d shells with fractional occupations oscillate without damping (Ir 5d7: no convergence in 300 cycles)
        mf.conv_tol, mf.damp, mf.diis_start_cycle, mf.max_cycle = 1e-11, 0.5, 8, 600
        overlap = mf.get_ovlp()
        spherical_fock(mf, lj_of_spinor_ao(mol))
        mf.get_occ = lambda mo_energy=None, mo_coeff=None: occupations_by_lj(
            mol, mo_energy, mo_coeff, overlap, self.shells, self.n_lowest)[0]
        # first solve: core Hamiltonian start (PySCF's minao guess fails for pseudo-atoms whose core removes a whole
        # minimal-basis shell, B q3: non-square overlap in minao_basis); later solves start from the previous density
        mf.init_guess = "1e"
        mf.kernel(dm0=self.dm)
        if not mf.converged:
            raise RuntimeError(f"pseudo-atom {mol.atom} {self.shells} not converged")
        self.dm = mf.make_rdm1()
        self.e_tot = mf.e_tot
        _, assignment = occupations_by_lj(mol, mf.mo_energy, mf.mo_coeff, overlap, self.shells, self.n_lowest)
        return eigenvalues_by_nlj(mf.mo_energy, assignment, self.shells)


def pseudo_atom(element, pseudo, k_by_l, valence, n_lowest=None, xc=None):
    """One solve of PseudoAtom; n_lowest default: lowest occupied n per l, else l + 1."""
    shells = shell_occupations(valence)
    if n_lowest is None:
        n_lowest = {l: min([n for n, ll in shells if ll == l], default=l + 1) for l in range(4)}
    return None, PseudoAtom(element, pseudo, valence, n_lowest, xc=xc).solve(k_by_l)

