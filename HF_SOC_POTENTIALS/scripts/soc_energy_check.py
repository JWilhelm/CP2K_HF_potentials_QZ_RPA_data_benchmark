#!/usr/bin/env python3
"""Spin-orbit energy and level shifts of the free atom: pseudopotential V_SO against all-electron X2C.

For every configuration of the fit (ref, cation) and of the transfer test (dication, promoted):
  all-electron: X2C-1e spinor HF with spin-orbit coupling minus the same with the spin-free X2C Hamiltonian
                (soc_atom.all_electron_x2c spin_free),
  pseudopotential: spinor HF with k_fit (and the HGH k_prior) minus the same with k = 0.
Printed: the spin-orbit energy E_SO = E(SOC) - E(no SOC), its change between configurations (all-electron E_SO contains the
spin-orbit energy of the core shells, which is nearly the same in all configurations, so only differences between
configurations compare with the pseudopotential), and the shift of every valence level (barycentre (2j+1)-weighted).
Usage: soc_energy_check.py <element>[-q<n>]   (reads soc_fit/<element>[-q<n>]/result.json)
"""
import json
import sys

import numpy as np

from gth_pyscf import pyscf_potential
from soc_atom import PseudoAtom, all_electron_x2c, barycentres
from soc_fit import HA_MEV, configurations, full_configuration, n_start, to_string
from soc_transfer import N_DIFFUSE, transfer_configurations
from uzh_check import VALENCE, potential_name

HA_EV = HA_MEV / 1000.0


def main():
    element, _, q = sys.argv[1].partition("-q")
    if q:
        VALENCE[element] = int(q)  # every routine below reads the valence charge from VALENCE
    work = f"soc_fit/{sys.argv[1]}"
    fit = json.load(open(f"{work}/result.json"))
    k_sets = {name: {int(l): np.array(m) for l, m in fit[name].items()} for name in ("k_fit", "k_prior")}
    k_zero = {l: np.zeros_like(m) for l, m in k_sets["k_fit"].items()}
    pseudo = pyscf_potential("HF_POTENTIALS", element, potential_name(element))[0]
    core, sets = configurations(element)
    sets.update(transfer_configurations(core, sets))
    sets = {k: v for k, v in sets.items() if not k.startswith("probe")}
    start = n_start(core)
    out = {}
    for key, valence in sets.items():
        config = to_string(valence, start)
        full = full_configuration(core, valence)
        e_soc, eps_soc, _ = all_electron_x2c(element, full, basis_name=fit["basis"], n_diffuse=N_DIFFUSE)
        e_sf, eps_sf, _ = all_electron_x2c(element, full, basis_name=fit["basis"], n_diffuse=N_DIFFUSE, spin_free=True)
        row = {"configuration": config,
               "AE": {"E_SO_eV": (e_soc - e_sf) * HA_EV,
                      "shift_eV": {f"{n} {l}": (b - barycentres(eps_sf, start)[(n, l)]) * HA_EV
                                   for (n, l), b in barycentres(eps_soc, start).items()},
                      "spin_free_splitting_meV": max([abs(eps_sf[(n, l, 2 * l + 1)] - eps_sf[(n, l, 2 * l - 1)])
                                                     for (n, l, twoj) in eps_sf if l > 0 and (n, l, 2 * l - 1) in eps_sf
                                                     and (n, l, 2 * l + 1) in eps_sf], default=0.0) * HA_MEV}}
        atom = PseudoAtom(element, pseudo, config, start, exponents=(0.03 / 2 ** N_DIFFUSE, 100.0, 2.0))
        eps0 = barycentres(atom.solve(k_zero), start)
        e0 = atom.e_tot
        for name, k in k_sets.items():
            b = barycentres(atom.solve(k), start)
            row[name] = {"E_SO_eV": (atom.e_tot - e0) * HA_EV,
                         "shift_eV": {f"{n} {l}": (b[(n, l)] - eps0[(n, l)]) * HA_EV for (n, l) in b}}
        out[key] = row
        print(element, key, config, json.dumps({m: row[m]["E_SO_eV"] for m in ("AE", "k_fit", "k_prior")}), flush=True)
        json.dump(out, open(f"{work}/soc_energy_check.json", "w"), indent=1)

    ref = out["ref"]
    print(f"\n{element}: E_SO and level shifts in eV (AE minus E_SO(ref) for configuration differences)")
    for key, row in out.items():
        line = f"  {key:9s} {row['configuration']:22s}"
        for m in ("AE", "k_fit", "k_prior"):
            line += f"  {m}: dE_SO-ref {row[m]['E_SO_eV'] - ref[m]['E_SO_eV']:+8.3f}"
        print(line)
    for m in ("AE", "k_fit", "k_prior"):
        print(f"  E_SO(ref) {m}: {ref[m]['E_SO_eV']:+.3f} eV; shifts ref: " +
              "  ".join(f"{k}: {v:+.3f}" for k, v in ref[m]["shift_eV"].items()))
    print(f"  spin-free AE largest p/d splitting (check, must be ~0): {ref['AE']['spin_free_splitting_meV']:.3g} meV")


main()
