#!/usr/bin/env python3
"""Tables of all spin-orbit test cases as CSV for the benchmark repository of the data pull request, from the fit folder
(soc_fit/<entry>/result.json, transfer.json, soc_energy_check.json; soc_molecule/<mol>.json), all energies in meV, bond
lengths in Angstrom. Pseudo-atom with the fitted k_ij (fit), with the HGH k_ij (HGH, where an HGH entry with the same
valence charge exists) against all-electron X2C (AE, dyall-v3z).
Writes soc_splittings.csv (j-splittings of the fit and transfer configurations), soc_level_shifts.csv (barycentre shifts of
the valence levels by spin-orbit coupling), soc_energy_changes.csv (E_SO(c) - E_SO(ref)), soc_molecules.csv and prints the
counts for the README."""
import csv
import glob
import json
import os

def entry_name(r):
    return f"{r['element']} {r['potential']}"

def entries():
    return sorted(p.split("/")[1] for p in glob.glob("soc_fit/*/soc_energy_check.json"))

def within(pp, ae, rel):
    return abs(pp - ae) <= rel * abs(ae)

split_rows, shift_rows, energy_rows = [], [], []
for e in entries():
    r = json.load(open(f"soc_fit/{e}/result.json"))
    name, has_hgh = entry_name(r), not r["prior"].startswith("none")
    for key, s in r["splittings_meV"].items():
        config, n, l = key.split()
        split_rows.append([name, config, "fit", n, l, s["AE"], s["fit"], s["prior"] if has_hgh else ""])
    t = json.load(open(f"soc_fit/{e}/transfer.json"))
    for config, d in t.items():
        for key, s in d["splittings_meV"].items():
            n, l = key.split()
            split_rows.append([name, config, "transfer", n, l, s["AE"], s["fit"], s["prior"] if has_hgh else ""])
    c = json.load(open(f"soc_fit/{e}/soc_energy_check.json"))
    for config, d in c.items():
        for key, ae in d["AE"]["shift_eV"].items():
            n, l = key.split()
            shift_rows.append([name, config, n, l, 1000 * ae, 1000 * d["k_fit"]["shift_eV"][key],
                               1000 * d["k_prior"]["shift_eV"][key] if has_hgh else ""])
        if config != "ref":
            de = {k: 1000 * (d[k]["E_SO_eV"] - c["ref"][k]["E_SO_eV"]) for k in ("AE", "k_fit", "k_prior")}
            energy_rows.append([name, config, de["AE"], de["k_fit"], de["k_prior"] if has_hgh else ""])

with open("soc_splittings.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["entry", "configuration", "used_in", "n", "l", "AE_meV", "fit_meV", "HGH_meV"])
    w.writerows(split_rows)
with open("soc_level_shifts.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["entry", "configuration", "n", "l", "AE_meV", "fit_meV", "HGH_meV"])
    w.writerows(shift_rows)
with open("soc_energy_changes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["entry", "configuration", "AE_meV", "fit_meV", "HGH_meV"])
    w.writerows(energy_rows)

molecules = open("molecules.txt").read().split()
mol_rows, not_reached = [], []
for m in molecules:
    d = json.load(open(f"soc_molecule/{m}.json")) if os.path.exists(f"soc_molecule/{m}.json") else {}
    keys = ("AE_SO", "AE_SF", "PP_k0", "PP_fit", "PP_HGH")
    if not all("r_e" in d.get(k, {}) for k in keys):
        not_reached.append(m)
        continue
    r = {k: d[k]["r_e"] for k in keys}
    mol_rows.append([m, r["AE_SO"], r["AE_SF"], r["PP_fit"], r["PP_k0"], r["PP_HGH"],
                     1000 * (r["AE_SO"] - r["AE_SF"]), 1000 * (r["PP_fit"] - r["PP_k0"]), 1000 * (r["PP_HGH"] - r["PP_k0"])])
with open("soc_molecules.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["molecule", "r_e_AE_SO_A", "r_e_AE_spin_free_A", "r_e_PP_fit_A", "r_e_PP_k0_A", "r_e_PP_HGH_A",
                "dr_SO_AE_mA", "dr_SO_fit_mA", "dr_SO_HGH_mA"])
    w.writerows(mol_rows)

large = [row for row in split_rows if abs(row[5]) >= 5]
for used in ("fit", "transfer"):
    rows = [row for row in large if row[2] == used]
    print(f"splittings ({used} configurations, |AE| >= 5 meV): {sum(within(r[6], r[5], 0.01) for r in rows)} / "
          f"{sum(within(r[6], r[5], 0.02) for r in rows)} of {len(rows)} within 1 % / 2 %")
    print("  outside 5 %: " + ", ".join(f"{r[0]} {r[1]} {r[3]}{'spdf'[int(r[4])]} {100*(r[6]-r[5])/abs(r[5]):+.0f} %"
                                         for r in rows if not within(r[6], r[5], 0.05)))
bound = [row for row in shift_rows if row[1] != "anion"]
print(f"level shifts (bound configurations): {sum(abs(r[5]-r[4]) <= max(20, 0.1*abs(r[4])) for r in bound)} of {len(bound)} "
      "within max(20 meV, 10 %)")
bound = [row for row in energy_rows if row[1] != "anion"]
print(f"E_SO changes (bound configurations): {sum(abs(r[3]-r[2]) <= max(20, 0.1*abs(r[2])) for r in bound)} of {len(bound)} "
      "within max(20 meV, 10 %)")
dev = [abs(r[7] - r[6]) for r in mol_rows]
print(f"molecules: {len(mol_rows)} of {len(molecules)} reached, SO bond shift within 3 / 5 mA of AE: "
      f"{sum(x <= 3 for x in dev)} / {sum(x <= 5 for x in dev)}; not reached: {', '.join(not_reached) or 'none'}")
print(f"entries: {len(entries())}")
