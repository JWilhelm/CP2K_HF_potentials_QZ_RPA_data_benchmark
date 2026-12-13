#!/usr/bin/env python3
"""Fit of the spin-orbit coefficients k_ij of a GTH-HF potential of the RPA runs (scalar part r_l, h_ij unchanged).

Training data: spin-orbit splittings Delta_nl = eps(n l j=l+1/2) - eps(n l j=l-1/2) of the free atom, all-electron
X2C-1e spinor Hartree-Fock (soc_atom.all_electron_x2c) against the spinor HF pseudo-atom with V_SO (soc_atom.PseudoAtom),
both spherically averaged, in the configurations
  ref     the valence configuration of Hutter's HF input (juerghutter_GTH/HF/<el>/q<n>/<el>.inp),
  cation  ref with one electron removed from the outermost shell,
  probe_l for every projector channel l >= 1 without an occupied shell, and for the p channel when its only occupied shells
          are semicore shells below the outermost s shell (Hg 5p6 6s2, Mo 4p6 5s2): the cation with 0.1 electron moved from its
          outermost shell into the lowest empty shell of l (gives the splitting of the valence shell of that channel; without
          it the transferability test gave Hg 6p 243 instead of 454 meV, Mo 5p +20 %).
          One-electron valence (Na q1, Cu q1, Au q1): no cation (it has no valence electron); the probes start from ref.
f channels get k_f = 0 and no probe: the all-electron splittings of the empty 4f/5f shells are small and negative (Ba -9,
Hg -80, In -29 meV), an indirect relativistic effect that a local L.S operator cannot represent; fitting them gave In
k_f = -0.74, which shortened the InCl bond by 30 mA against -0.9 mA all-electron (soc_channel_check.py).
Also fitted: the shift of the (2j+1)-weighted barycentre of every valence shell nl by spin-orbit coupling, all-electron
X2C minus spin-free X2C against pseudo-atom with k minus k = 0, and the change of the spin-orbit energy
E_SO = E(SOC) - E(no SOC) from ref to every other configuration (the all-electron E_SO itself contains the core). Splittings alone allowed large k of opposite sign on the
two p projectors (Cs k_11 -16.6, k_22 6.4) whose second-order mixing shifted the filled Cs 5s level by +0.88 eV and the 5p
barycentre by -0.51 eV (all-electron +0.007 and -0.03 eV); in bcc Cs this gave -6.3 eV per atom and a +50 mA lattice
constant (soc_energy_check.py). Splittings and shifts alone moved E_SO(dication) - E_SO(ref) of Bi from 215 to 186 meV
(all-electron 234 meV), hence the energy term.
Cost: sum over splittings of ((Delta_PP - Delta_AE) / tol)^2, tol = max(0.5 meV, 2 % |Delta_AE|), plus the same for the
barycentre shifts with tol = max(5 meV, 20 % |shift_AE|), plus the same for the E_SO changes with tol = max(5 meV, 5 %),
plus a weak Tikhonov term
0.1^2 sum ((k - k_prior) / max(|k_prior|, 0.05))^2 that only fixes directions the data do not determine.
k_prior: the HGH k_ij of GTH_SOC_POTENTIALS (same valence charge, LDA/PADE preferred) mapped onto the GTH-HF projectors by
equal matrix elements over normalised Gaussians r^l exp(-a r^2) (a from 0.05 to 50 bohr^-2), as 0230 fit_k_pb_q22.py.

Usage: soc_fit.py <element>[-q<n>] [basis] ; writes soc_fit/<element>[-q<n>]/{reference.json,result.json,log.txt}
  -q<n>: another valence variant of the same element in HF_POTENTIALS (Al-q3, Pb-q14), default the one of uzh_check.VALENCE
"""
import json
import os
import re
import sys
import time
from math import gamma, sqrt

import numpy as np
from scipy.optimize import least_squares

from soc_atom import PseudoAtom, all_electron_x2c, barycentres, splittings, shell_occupations, L_LETTERS
from gth_pyscf import pyscf_potential
from gth_entries import read_entries, parse
from uzh_check import VALENCE, potential_name, active

HA_MEV = 27211.386
NOBLE = {"[He]": "1s2", "[Ne]": "1s2 2s2 2p6", "[Ar]": "1s2 2s2 2p6 3s2 3p6",
         "[Kr]": "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6", "[Xe]": "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 5s2 5p6"}


def shells_by_l(configuration):
    """'[Kr] 5d10 6s1' -> {l: [occupations in order of n]}, shells renumbered from l + 1 in the order given (CP2K ATOM
    packs the shells of each l the same way, so Hutter's '[Kr] 5d10' means 4d10)."""
    for k, v in NOBLE.items():
        configuration = configuration.replace(k, v)
    by_l = {}
    for token in configuration.split():
        n, letter, occ = re.fullmatch(r"(\d+)([spdf])([\d.]+)", token).groups()
        by_l.setdefault(L_LETTERS.index(letter), []).append((int(n), float(occ)))
    return {l: [o for _, o in sorted(v)] for l, v in by_l.items()}


def to_string(by_l, start=None):
    start = start or {}
    return " ".join(f"{start.get(l, l + 1) + i}{L_LETTERS[l]}{o:g}" for l in sorted(by_l)
                    for i, o in enumerate(by_l[l]) if o > 0)


def configurations(element):
    """(core shells by l, {name: valence shells by l}) for the fit."""
    q = VALENCE[element]
    if element == "Al" and q == 11:
        text, core = open("juerghutter_GTH/HF/Al/q3/Al.inp").read(), "[He]"
    else:
        text = open(f"juerghutter_GTH/HF/{element}/q{q}/{element}.inp").read()
        core = active(text, "CORE")[0]
    full, core = shells_by_l(active(text, "ELECTRON_CONFIGURATION")[0]), shells_by_l(core)
    valence = {l: occ[len(core.get(l, [])):] for l, occ in full.items() if len(occ) > len(core.get(l, []))}
    assert abs(sum(map(sum, valence.values())) - q) < 1e-9, (element, valence)

    def outermost(v):
        """(l, index) of the shell an electron is taken from: highest n, s/p before d/f of the same n."""
        start = {l: len(core.get(l, [])) + l + 1 for l in v}
        cand = [(start[l] + i + (0.7 if l >= 2 else 0), l, i) for l in v for i, o in enumerate(v[l]) if o > 0]
        return max(cand)[1:]

    def remove(v, amount):
        v = {l: list(o) for l, o in v.items()}
        l, i = outermost(v)
        v[l][i] -= amount
        return v

    sets = {"ref": valence} if q == 1 else {"ref": valence, "cation": remove(valence, 1.0)}
    probe_start = sets["ref"] if q == 1 else sets["cation"]
    nchan = parse(read_entries("HF_POTENTIALS")[(element, potential_name(element))])["nprj"]
    start = {l: len(core.get(l, [])) + l + 1 for l in range(4)}
    n_outer = start[0] + max(i for i, o in enumerate(valence.get(0, [0])) if o > 0) if valence.get(0) else 0
    for l in range(1, min(nchan, 3)):  # no f channel: k_f = 0 (see module docstring)
        p_below_outer = l == 1 and valence.get(1) and start[1] + len(valence[1]) - 1 < n_outer
        if not any(o > 0 for o in valence.get(l, [])) or p_below_outer:
            v = remove(probe_start, 0.1)
            v.setdefault(l, []).append(0.1)
            sets[f"probe_{L_LETTERS[l]}"] = v
    return core, sets


def n_start(core):
    return {l: len(core.get(l, [])) + l + 1 for l in range(4)}


def full_configuration(core, valence):
    by_l = {l: list(core.get(l, [])) + list(valence.get(l, [])) for l in set(core) | set(valence)}
    return to_string(by_l)


# ---------------------------------------------------------------------------------------------------------------------
def projector_overlaps(alpha, l, rl, n):
    """<g_a|p_i> for normalised g_a = r^l exp(-a r^2) and HGH projectors p_i (radial parts, HGH Eq. 3)."""
    o = np.zeros((len(alpha), n))
    for a, al in enumerate(alpha):
        ng = 1 / sqrt(gamma(l + 1.5) / (2 * (2 * al) ** (l + 1.5)))
        for i in range(1, n + 1):
            npj = sqrt(2) / (rl ** (l + (4 * i - 1) / 2) * sqrt(gamma(l + (4 * i - 1) / 2)))
            beta = al + 1 / (2 * rl ** 2)
            o[a, i - 1] = ng * npj * gamma(l + i + 0.5) / (2 * beta ** (l + i + 0.5))
    return o


def prior_k(element, pseudo):
    """k_prior per l >= 1 from the HGH potential of GTH_SOC_POTENTIALS with the same valence charge (LDA/PADE, else any)."""
    entries = read_entries("GTH_SOC_POTENTIALS")
    q = VALENCE[element]
    names = [n for (el, n) in entries if el == element and n.endswith(f"-q{q}")]
    names.sort(key=lambda n: (not ("LDA" in n or "PADE" in n), n))
    out = {l: np.zeros((pseudo[5 + l][1],) * 2) for l in range(1, min(pseudo[4], 3))}
    if not names:
        return out, "none (no HGH entry with this valence charge: k_prior = 0)"
    hgh, k_hgh = pyscf_potential("GTH_SOC_POTENTIALS", element, names[0])
    alphas = np.geomspace(0.05, 50.0, 40)
    for l in out:
        n = pseudo[5 + l][1]
        if l not in k_hgh or l >= hgh[4] or n == 0:
            continue
        o_h = projector_overlaps(alphas, l, hgh[5 + l][0], hgh[5 + l][1])
        o_f = projector_overlaps(alphas, l, pseudo[5 + l][0], n)
        target = o_h @ k_hgh[l] @ o_h.T
        idx = [(i, j) for i in range(n) for j in range(i, n)]
        a = np.array([[o_f[x, i] * o_f[y, j] + (o_f[x, j] * o_f[y, i] if i != j else 0) for i, j in idx]
                      for x in range(len(alphas)) for y in range(len(alphas))])
        coef, *_ = np.linalg.lstsq(a, target.ravel(), rcond=None)
        for (i, j), c in zip(idx, coef):
            out[l][i, j] = out[l][j, i] = c
    return out, names[0]


def main():
    element, _, q = sys.argv[1].partition("-q")
    if q:
        VALENCE[element] = int(q)  # every routine below reads the valence charge from VALENCE
    basis = sys.argv[2] if len(sys.argv) > 2 else "dyall_v3z"
    work = f"soc_fit/{sys.argv[1]}"
    os.makedirs(work, exist_ok=True)
    log = open(f"{work}/log.txt", "a")

    def say(text):
        log.write(text + "\n"); log.flush(); print(text, flush=True)

    name = potential_name(element)
    pseudo = pyscf_potential("HF_POTENTIALS", element, name)[0]
    core, sets = configurations(element)
    start = n_start(core)
    say(f"{element} {name}, core {to_string(core)}; basis {basis}; configurations: " +
        "; ".join(f"{k}: {to_string(v, start)}" for k, v in sets.items()))

    # all-electron reference (cached)
    ref_path = f"{work}/reference_{basis}.json"
    reference = json.load(open(ref_path)) if os.path.exists(ref_path) else {}
    # cation first: its density starts the neutral atom (Tl 6p1 does not converge in 400 cycles from the default guess)
    dm = None
    for key in sorted(sets, key=lambda k: k != "cation"):
        if key in reference:
            continue
        t = time.time()
        _, eps, dm = all_electron_x2c(element, full_configuration(core, sets[key]), basis_name=basis, dm0=dm)
        reference[key] = {f"{n} {l}": d for (n, l), d in splittings(eps).items()}
        json.dump(reference, open(ref_path, "w"), indent=1)
        say(f"  AE X2C {key}: " + "  ".join(f"{k}: {1000*27.211386*d:.2f} meV" for k, d in reference[key].items())
            + f"  ({time.time()-t:.0f} s)")

    # all-electron barycentre shifts and spin-orbit energy (X2C minus spin-free X2C, cached)
    soc_path = f"{work}/reference_soc_{basis}.json"
    soc_reference = json.load(open(soc_path)) if os.path.exists(soc_path) else {}
    for key in sorted(sets, key=lambda k: k != "cation"):
        if key in soc_reference:
            continue
        t = time.time()
        full = full_configuration(core, sets[key])
        e, eps, dm = all_electron_x2c(element, full, basis_name=basis, dm0=dm)
        e_sf, eps_sf, _ = all_electron_x2c(element, full, basis_name=basis, dm0=dm, spin_free=True)
        b, b_sf = barycentres(eps, start), barycentres(eps_sf, start)
        soc_reference[key] = {"shifts": {f"{n} {l}": b[(n, l)] - b_sf[(n, l)] for (n, l) in b}, "E_SO": e - e_sf}
        json.dump(soc_reference, open(soc_path, "w"), indent=1)
        say(f"  AE X2C {key} barycentre shifts: " + "  ".join(f"{k}: {HA_MEV*d:.1f} meV"
                                                             for k, d in soc_reference[key]["shifts"].items())
            + f"  E_SO {soc_reference[key]['E_SO']*HA_MEV:.1f} meV ({time.time()-t:.0f} s)")
    shift_reference = {key: v["shifts"] for key, v in soc_reference.items()}
    eso_reference = {key: v["E_SO"] - soc_reference["ref"]["E_SO"] for key, v in soc_reference.items() if key != "ref"}

    atoms = {key: PseudoAtom(element, pseudo, to_string(v, start), start) for key, v in sets.items()}
    k0, prior_name = prior_k(element, pseudo)
    params = [(l, i, j) for l in sorted(k0) for i in range(len(k0[l])) for j in range(i, len(k0[l]))]
    say(f"  k_prior from {prior_name}; {len(params)} parameters")
    x0 = np.array([k0[l][i, j] for l, i, j in params])
    scale = np.maximum(np.abs(x0), 0.05)

    def k_of(x):
        k = {l: np.zeros_like(m) for l, m in k0.items()}
        for (l, i, j), v in zip(params, x):
            k[l][i, j] = k[l][j, i] = v
        return k

    def pp_splittings_and_shifts(x):
        """splittings, barycentre shifts and E_SO changes from ref of the pseudo-atoms with k_of(x)"""
        out, shifts, e_so = {}, {}, {}
        for key, atom in atoms.items():
            eps = atom.solve(k_of(x))
            e_so[key] = atom.e_tot - e_tot_k0[key]
            for (n, l), d in splittings(eps).items():
                out[(key, f"{n} {l}")] = d
            for (n, l), b in barycentres(eps, start).items():
                shifts[(key, f"{n} {l}")] = b - barycentres_k0[key][(n, l)]
        return out, shifts, {key: v - e_so["ref"] for key, v in e_so.items() if key != "ref"}

    def pp_splittings(x):
        return pp_splittings_and_shifts(x)[0]

    barycentres_k0, e_tot_k0 = {}, {}
    for key, atom in atoms.items():
        barycentres_k0[key] = barycentres(atom.solve(k_of(np.zeros_like(x0))), start)
        e_tot_k0[key] = atom.e_tot

    # only valence shells (n >= first n outside the core of that l): the pseudo-atom has no core shells
    keys = [(key, s) for key in sets for s in reference[key]
            if int(s.split()[0]) >= start[int(s.split()[1])]]

    shift_keys = [(key, s) for key in sets for s in shift_reference[key]]

    def residuals(x):
        pp, shifts, e_so = pp_splittings_and_shifts(x)
        r = [(pp[k] - reference[k[0]][k[1]]) / max(0.5 / HA_MEV, 0.02 * abs(reference[k[0]][k[1]]))
             for k in keys]
        r += [(shifts[k] - shift_reference[k[0]][k[1]]) / max(5.0 / HA_MEV, 0.2 * abs(shift_reference[k[0]][k[1]]))
              for k in shift_keys]
        r += [(e_so[k] - eso_reference[k]) / max(5.0 / HA_MEV, 0.05 * abs(eso_reference[k])) for k in eso_reference]
        return np.array(r + list(0.1 * (x - x0) / scale))

    def table(label, x):
        pp = pp_splittings(x)
        say(f"  {label}: " + "  ".join(f"{k[0]} {k[1]}: {pp.get(k, float('nan'))*HA_MEV:.2f}/{reference[k[0]][k[1]]*HA_MEV:.2f}"
                                       for k in keys) + "  (PP/AE meV)")
        return pp

    pp_zero = table("k = 0", np.zeros_like(x0))
    pp_prior = table("k_prior", x0)
    if params:
        # x_scale "jac": a weakly coupled channel (At d, k_d about 2 from a prior of 0.03) is not reached with fixed scales
        fit = least_squares(residuals, x0, x_scale="jac", diff_step=1e-3, xtol=1e-10, ftol=1e-10, max_nfev=200)
        x_fit, cost, nfev = fit.x, 2 * fit.cost, fit.nfev
    else:  # no projector with l >= 1 (B q3, O q6): the potential has no spin-orbit term
        x_fit, cost, nfev = x0, float(np.sum(residuals(x0) ** 2)), 0
    pp_fit = table("fit", x_fit)
    _, shifts_fit, e_so_fit = pp_splittings_and_shifts(x_fit)
    say("  barycentre shifts fit/AE meV: " + "  ".join(
        f"{k[0]} {k[1]}: {shifts_fit[k]*HA_MEV:.1f}/{shift_reference[k[0]][k[1]]*HA_MEV:.1f}" for k in shift_keys))
    say("  E_SO - E_SO(ref) fit/AE meV: " + "  ".join(
        f"{k}: {e_so_fit[k]*HA_MEV:.1f}/{eso_reference[k]*HA_MEV:.1f}" for k in eso_reference))
    k_fit = k_of(x_fit)
    result = {"element": element, "potential": name, "basis": basis, "prior": prior_name,
              "k_fit": {l: m.tolist() for l, m in k_fit.items()}, "k_prior": {l: m.tolist() for l, m in k0.items()},
              "splittings_meV": {f"{k[0]} {k[1]}": {"AE": reference[k[0]][k[1]] * HA_MEV, "fit": pp_fit[k] * HA_MEV,
                                                    "prior": pp_prior.get(k, np.nan) * HA_MEV,
                                                    "k0": pp_zero.get(k, np.nan) * HA_MEV} for k in keys},
              "barycentre_shifts_meV": {f"{k[0]} {k[1]}": {"AE": shift_reference[k[0]][k[1]] * HA_MEV,
                                                           "fit": shifts_fit[k] * HA_MEV} for k in shift_keys},
              "spin_orbit_energy_change_meV": {k: {"AE": eso_reference[k] * HA_MEV, "fit": e_so_fit[k] * HA_MEV}
                                               for k in eso_reference},
              "configurations": {k: to_string(v, start) for k, v in sets.items()}}
    json.dump(result, open(f"{work}/result.json", "w"), indent=1)
    say(f"  done, cost {cost:.3g}, nfev {nfev}")


if __name__ == "__main__":
    main()
