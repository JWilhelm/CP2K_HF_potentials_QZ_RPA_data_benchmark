"""RPA lattice constants of the elemental metals computed with the QZ-RPA-METAL basis sets.
Reads the CP2K outputs <El>_c2400_a<a>.out in inputs_outputs/<El>/, takes the RPA total energy
E^DFT - E^xc + E^EXX + E_c^RPA of every lattice constant a, fits a Birch-Murnaghan equation of state E(V)
(V = volume per atom) and compares a0 with the experimental lattice constant with zero-point and thermal
expansion removed (static experimental value). With SOC: a0 + Delta_SOC, the spin-orbit shift of the PBE lattice constant
from ABINIT (spin_orbit_shift_abinit/delta_soc.json, same GTH-HF potentials with the k_ij of HF_SOC_POTENTIALS).
Writes rpa_lattice_constants_qz_rpa_metal.csv.
usage: python3 fit_rpa_lattice_constants.py <QZ_RPA_METAL folder>"""
import csv
import json
import glob
import gzip
import os
import re
import sys

import numpy as np
from scipy.optimize import curve_fit

HA_TO_EV = 27.211386
EV_PER_A3_TO_GPA = 160.21766
ATOMS_PER_CONVENTIONAL_CELL = {"bcc": 2, "fcc": 4}
METALS = {  # element: lattice, potential, basis (names as in the CP2K data files)
    "Na": ("bcc", "GTH-HF-q9", "QZ-RPA-METAL"), "K": ("bcc", "GTH-HF-q9", "QZ-RPA-METAL"),
    "Rb": ("bcc", "GTH-HF-q9", "QZ-RPA-METAL"), "Cs": ("bcc", "GTH-HF-q9", "QZ-RPA-METAL"),
    "Ca": ("fcc", "GTH-HF-q10", "QZ-RPA-METAL"), "Sr": ("fcc", "GTH-HF-q10", "QZ-RPA-METAL"),
    "Ba": ("bcc", "GTH-HF-q10", "QZ-RPA-METAL"),
}


def birch_murnaghan(v, e0, v0, b0, b0p):
    x = (v0 / v) ** (2.0 / 3.0)
    return e0 + 9.0 * v0 * b0 / 16.0 * ((x - 1.0) ** 3 * b0p + (x - 1.0) ** 2 * (6.0 - 4.0 * x))


def read_points(folder, element):
    points = []
    for out in sorted(glob.glob(f"{folder}/inputs_outputs/{element}/{element}_c2400_a*.out.gz")):
        text = gzip.open(out, "rt").read()
        a = float(re.search(r"_a(\d+\.\d+)\.out", out).group(1))
        energy = re.findall(r"Total energy E\^DFT-E\^xc\+E\^EXX\+E_c\^RPA:\s+(-?\d+\.\d+)", text)
        if not energy or "SCF run NOT converged" in text:
            sys.exit(f"{out}: no RPA energy or SCF not converged")
        inp = gzip.open(out.replace(".out.gz", ".inp.gz"), "rt").read()
        n_atoms = len(re.findall(rf"^\s*{element}\s+-?\d", inp, re.M))
        points.append((a, float(energy[-1]) / n_atoms))
    return np.array(points)


folder = sys.argv[1]
experiment = {}
for row in csv.DictReader(open(f"{folder}/experimental_lattice_constants.csv")):
    experiment[row["element"]] = row
soc_shift = json.load(open(f"{folder}/spin_orbit_shift_abinit/delta_soc.json"))
rows = []
for element, (lattice, potential, basis) in METALS.items():
    a, e = read_points(folder, element).T
    v = a**3 / ATOMS_PER_CONVENTIONAL_CELL[lattice]
    e_ev = (e - e.min()) * HA_TO_EV
    start = (0.0, v[np.argmin(e_ev)], 0.1, 4.0)
    p, _ = curve_fit(birch_murnaghan, v, e_ev, p0=start, maxfev=20000)
    rms_mev = 1000 * np.sqrt(np.mean((birch_murnaghan(v, *p) - e_ev) ** 2))
    a0 = (p[1] * ATOMS_PER_CONVENTIONAL_CELL[lattice]) ** (1.0 / 3.0)
    if not a.min() < a0 < a.max():
        sys.exit(f"{element}: minimum {a0:.4f} outside the computed lattice constants")
    exp = experiment[element]
    a_static = float(exp["a_exp_static"])
    rows.append({"element": element, "lattice": lattice, "potential": potential, "basis": basis,
                 "n_points": len(a), "a_min": f"{a.min():.4f}", "a_max": f"{a.max():.4f}",
                 "a0_rpa": f"{a0:.4f}", "B0_GPa": f"{p[2] * EV_PER_A3_TO_GPA:.1f}", "B0_prime": f"{p[3]:.2f}",
                 "fit_rms_meV": f"{rms_mev:.3f}", "a_exp": exp["a_exp"], "T_exp_K": exp["T_exp_K"],
                 "a_exp_static": exp["a_exp_static"], "deviation_from_static_exp_pct": f"{100 * (a0 / a_static - 1):+.2f}",
                 "delta_soc_pbe_mA": "", "a0_rpa_with_soc": "", "deviation_with_soc_pct": "", "source_a_exp": exp["source"]})
    (soc,) = soc_shift[element].values()
    a0_soc = a0 + soc["delta_mA"] / 1000
    rows[-1].update({"delta_soc_pbe_mA": f"{soc['delta_mA']:+.2f}", "a0_rpa_with_soc": f"{a0_soc:.4f}",
                     "deviation_with_soc_pct": f"{100 * (a0_soc / a_static - 1):+.2f}"})
with open(f"{folder}/rpa_lattice_constants_qz_rpa_metal.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(f"{r['element']:3s} {r['lattice']} a0 {r['a0_rpa']}  static exp {r['a_exp_static']}  {r['deviation_from_static_exp_pct']} %  "
          f"with SOC {r['a0_rpa_with_soc']} {r['deviation_with_soc_pct']} %  B0 {r['B0_GPa']} GPa  rms {r['fit_rms_meV']} meV  ({r['n_points']} points)")
