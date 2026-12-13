"""Spin-orbit shift of the PBE lattice constant per metal: Birch-Murnaghan fit of the nine ABINIT energies without and
with SOC (run.abo of <tag>/<variant>), Delta_SOC = a0(SOC) - a0(no SOC), at every cutoff present.
usage: python delta_soc.py  (run in a run folder of soc_abinit_12dec on Otus, e.g. redo_4ef7f1b; writes delta_soc.json and prints a table)"""
import glob
import json
import re
import numpy as np
from scipy.optimize import curve_fit

NAT = {"fcc": 4, "bcc": 2}


def birch_murnaghan(v, e0, v0, b0, b0p):
    x = (v0 / v) ** (2.0 / 3.0)
    return e0 + 9.0 * v0 * b0 / 16.0 * ((x - 1.0) ** 3 * b0p + (x - 1.0) ** 2 * (6.0 - 4.0 * x))


def a0_from_run(folder):
    abi = open(f"{folder}/run.abi").read()
    lattice = abi.split()[1]
    text = open(f"{folder}/run.abo").read().split("END DATASET(S)")[-1]
    acell = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"acell(\d+)\s+([-\d.E+]+)", text)}
    etot = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"etotal(\d+)\s+([-\d.E+]+)", text)}
    for m in re.finditer(r"^(?:spinmagntarget|magconon)(\d+)", abi, re.M):  # preparatory dataset with fixed moment, not a point of E(a)
        etot.pop(int(m.group(1)), None)
    a = np.array([acell[i] for i in sorted(etot)]) * 0.529177210903  # bohr -> Angstrom
    e = np.array([etot[i] for i in sorted(etot)]) * 27211.386  # Ha -> meV
    v = a ** 3 / NAT[lattice]
    e = e - e.min()
    c2, c1, c0 = np.polyfit(v, e, 2)  # parabola E(V) gives the start values V0 and B0 = V0 d2E/dV2
    v_start = -c1 / (2.0 * c2)
    p, _ = curve_fit(birch_murnaghan, v, e, p0=[c0 - c1 ** 2 / (4.0 * c2), v_start, 2.0 * c2 * v_start, 4.0])
    a0 = (NAT[lattice] * p[1]) ** (1.0 / 3.0)
    rms = np.sqrt(np.mean((birch_murnaghan(v, *p) - e) ** 2))
    return a0, rms, int(np.argmin(e)), len(e)


results = {}
for tag in sorted({f.split("/")[0] for f in glob.glob("*/nosoc_e*")}):
    row = {}
    ecuts = sorted(int(f.split("_e")[-1]) for f in glob.glob(f"{tag}/nosoc_e*"))
    for ecut in ecuts:
        try:
            a_no, r_no, i_no, n_no = a0_from_run(f"{tag}/nosoc_e{ecut}")
            a_so, r_so, i_so, n_so = a0_from_run(f"{tag}/soc_e{ecut}")
        except (FileNotFoundError, KeyError, RuntimeError, ValueError) as err:
            row[f"e{ecut}"] = {"error": str(err)}
            continue
        row[f"e{ecut}"] = {"a0_nosoc": a_no, "a0_soc": a_so, "delta_mA": 1000 * (a_so - a_no),
                           "rms_meV": max(r_no, r_so), "min_index": [i_no, i_so], "points": [n_no, n_so]}
    results[tag] = row
    cells = [f"e{e} " + (f"{row[f'e{e}']['delta_mA']:+7.2f} (rms {row[f'e{e}']['rms_meV']:.3f}, min {row[f'e{e}']['min_index']})"
             if "delta_mA" in row[f"e{e}"] else row[f"e{e}"]["error"][:30]) for e in ecuts]
    print(f"{tag:8s} " + " | ".join(cells))
json.dump(results, open("delta_soc.json", "w"), indent=1)
