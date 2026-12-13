#!/usr/bin/env python3
"""Transferability test of the fitted spin-orbit coefficients (soc_fit/<el>/result.json): spin-orbit splittings of the
spinor HF pseudo-atom with the fitted k_ij against all-electron X2C-1e HF in configurations that were NOT in the fit:
  dication  ref with two electrons removed from the outermost shells,
  promoted  ref with one electron moved from the outermost s shell into the p shell of the same n (noble gases, whose
            np shell is full: one electron from np into (n+1)s),
  anion     ref with one electron added to an open outermost p shell (p1 to p5 elements only).
Same Hamiltonians and spherical averaging as soc_fit.py; both bases get N_DIFFUSE more diffuse exponents per l (the anion
As- 4p splitting is 307/271 meV PP/AE in the fit bases and 338/337 meV with two more, soc_basis_check.py). A configuration whose SCF does not converge is written
with the error message to transfer.json and counted as failed.

Usage: soc_transfer.py <element>[-q<n>] ; writes soc_fit/<element>[-q<n>]/transfer.json (-q<n>: valence variant as in soc_fit.py)
"""
import json
import sys

import numpy as np

from soc_atom import PseudoAtom, all_electron_x2c, splittings
from gth_pyscf import pyscf_potential
from soc_fit import HA_MEV, configurations, full_configuration, n_start, to_string
from uzh_check import VALENCE, potential_name

N_DIFFUSE = 2


def transfer_configurations(core, sets):
    """{name: valence shells by l} of the test configurations, built from the fit configurations ref and cation."""
    ref, cation = sets["ref"], sets.get("cation")  # no cation for one-electron valence (soc_fit.configurations)
    start = n_start(core)

    def copy(v):
        return {l: list(o) for l, o in v.items()}

    def outermost(v):
        cand = [(start[l] + i + (0.7 if l >= 2 else 0), l, i) for l in v for i, o in enumerate(v[l]) if o > 0]
        return max(cand)[1:]

    out = {}
    if cation and sum(map(sum, cation.values())) > 1.5:
        dication = copy(cation)
        l, i = outermost(dication)
        dication[l][i] -= 1.0
        out["dication"] = dication
    if any(o > 0 for o in ref.get(0, [])):
        promoted = copy(ref)
        i_s = max(i for i, o in enumerate(promoted[0]) if o > 0)
        n_s = start[0] + i_s
        promoted[0][i_s] -= 1.0
        p = promoted.setdefault(1, [])
        i_p = n_s - start[1]  # p shell with the same n as the s shell
        while len(p) <= i_p:
            p.append(0.0)
        if p[i_p] < 6:
            p[i_p] += 1.0
        else:  # closed s2 p6 shell (noble gases): ns2 np5 (n+1)s1
            promoted[0][i_s] += 1.0
            p[i_p] -= 1.0
            promoted[0].append(1.0)
        out["promoted"] = promoted
    p = ref.get(1, [])
    if p and 1 <= p[-1] <= 5 and start[1] + len(p) - 1 == max(start[l] + len(o) - 1 for l, o in ref.items() if l < 2):
        anion = copy(ref)
        anion[1][-1] += 1.0
        out["anion"] = anion
    return out


def main():
    element, _, q = sys.argv[1].partition("-q")
    if q:
        VALENCE[element] = int(q)  # every routine below reads the valence charge from VALENCE
    work = f"soc_fit/{sys.argv[1]}"
    fit = json.load(open(f"{work}/result.json"))
    k_fit = {int(l): np.array(m) for l, m in fit["k_fit"].items()}
    k_prior = {int(l): np.array(m) for l, m in fit["k_prior"].items()}
    pseudo = pyscf_potential("HF_POTENTIALS", element, potential_name(element))[0]
    core, sets = configurations(element)
    start = n_start(core)
    result = {}
    for key, valence in transfer_configurations(core, sets).items():
        config = to_string(valence, start)
        try:
            _, eps, _ = all_electron_x2c(element, full_configuration(core, valence), basis_name=fit["basis"], n_diffuse=N_DIFFUSE)
            ae = splittings(eps)
            atom = PseudoAtom(element, pseudo, config, start, exponents=(0.03 / 2 ** N_DIFFUSE, 100.0, 2.0))
            pp_fit, pp_prior = splittings(atom.solve(k_fit)), splittings(atom.solve(k_prior))
        except RuntimeError as error:  # SCF not converged: recorded as failed, never dropped
            result[key] = {"configuration": config, "failed": str(error)}
            print(element, key, config, "FAILED", error, flush=True)
            continue
        rows = {}
        for (n, l), d in ae.items():
            if n >= start[l] and (n, l) in pp_fit:
                rows[f"{n} {l}"] = {"AE": d * HA_MEV, "fit": pp_fit[(n, l)] * HA_MEV,
                                    "prior": pp_prior.get((n, l), np.nan) * HA_MEV}
        result[key] = {"configuration": config, "splittings_meV": rows}
        print(element, key, config, "  ".join(f"{s}: {r['fit']:.2f}/{r['AE']:.2f}" for s, r in rows.items()),
              "(PP fit/AE meV)", flush=True)
    json.dump(result, open(f"{work}/transfer.json", "w"), indent=1)


if __name__ == "__main__":
    main()
