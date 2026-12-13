"""ABINIT inputs for the spin-orbit shift of the PBE lattice constant of the 0182 metals, second version
(refitted spin-orbit k_ij; converged plane-wave cutoffs; magnetic metals start from a constrained moment).
Each metal: GTH-HF potential of the given spin-orbit potential file, PBE, Fermi-Dirac 1000 K, Gamma-centred 20x20x20,
nine lattice constants from 0.97 to 1.05 times the static experimental value (Pb_q14: 1.01 to 1.17, its PBE
minimum lies near 1.07), run without SOC (nspinor 1) and with SOC (nspinor 2, so_psp 1) at one cutoff per metal.
Cutoffs from the convergence of E(a) without SOC (12 Dec 2026): 300 Ha Al_q11, 220 Ha Na, 160 Ha V Cu Fe Ni, 90 Ha all others.
Fe and Ni: spinat alone does not magnetise the start density of these HGH potentials (no atomic density), so dataset 10
at the centre lattice constant fixes the moment (no SOC: spinmagntarget; SOC: penalty on the local moment, magconon 2)
and dataset 1 starts from its wavefunctions; datasets 1-9 have a free moment. The penalty SCF oscillates at 1e-6 Ha,
so dataset 10 with SOC stops at toldfe 1e-6 or 40 steps (it only has to give a magnetic start). delta_soc.py skips dataset 10.
usage: python make_inputs_v2.py <potential file> <output folder>   (writes <folder>/<tag>/<variant>/run.abi, <tag>.hgh, tasks.txt)"""
import os
import subprocess
import sys

# tag: element, potential name, Z, lattice, static experimental a (Angstrom), cutoff (Ha), PBE moment (muB), first scale
METALS = [
    ("Na", "Na", "GTH-HF-q9", 11, "bcc", 4.209, 220, 0, 0.97), ("K", "K", "GTH-HF-q9", 19, "bcc", 5.212, 90, 0, 0.97),
    ("Rb", "Rb", "GTH-HF-q9", 37, "bcc", 5.684, 90, 0, 0.97), ("Cs", "Cs", "GTH-HF-q9", 55, "bcc", 6.037, 90, 0, 0.97),
    ("Ca", "Ca", "GTH-HF-q10", 20, "fcc", 5.555, 90, 0, 0.97), ("Sr", "Sr", "GTH-HF-q10", 38, "fcc", 6.041, 90, 0, 0.97),
    ("Ba", "Ba", "GTH-HF-q10", 56, "bcc", 5.003, 90, 0, 0.97), ("Al_q3", "Al", "GTH-HF-q3", 13, "fcc", 4.019, 90, 0, 0.97),
    ("Al_q11", "Al", "GTH-HF-q11", 13, "fcc", 4.019, 300, 0, 0.97), ("Pb_q14", "Pb", "GTH-HF-q14", 82, "fcc", 4.901, 90, 0, 1.01),
    ("Pb_q22", "Pb", "GTH-HF-q22", 82, "fcc", 4.901, 90, 0, 0.97), ("Cu", "Cu", "GTH-HF-q19", 29, "fcc", 3.595, 160, 0, 0.97),
    ("Ag", "Ag", "GTH-HF-q19", 47, "fcc", 4.063, 90, 0, 0.97), ("Au", "Au", "GTH-HF-q19", 79, "fcc", 4.064, 90, 0, 0.97),
    ("Pd", "Pd", "GTH-HF-q18", 46, "fcc", 3.876, 90, 0, 0.97), ("Pt", "Pt", "GTH-HF-q18", 78, "fcc", 3.913, 90, 0, 0.97),
    ("Rh", "Rh", "GTH-HF-q17", 45, "fcc", 3.794, 90, 0, 0.97), ("Ir", "Ir", "GTH-HF-q17", 77, "fcc", 3.832, 90, 0, 0.97),
    ("V", "V", "GTH-HF-q13", 23, "bcc", 3.024, 160, 0, 0.97), ("Nb", "Nb", "GTH-HF-q13", 41, "bcc", 3.299, 90, 0, 0.97),
    ("Mo", "Mo", "GTH-HF-q14", 42, "bcc", 3.144, 90, 0, 0.97), ("W", "W", "GTH-HF-q14", 74, "bcc", 3.162, 90, 0, 0.97),
    ("Ta", "Ta", "GTH-HF-q13", 73, "bcc", 3.299, 90, 0, 0.97), ("Fe", "Fe", "GTH-HF-q16", 26, "bcc", 2.853, 160, 2.2, 0.97),
    ("Ni", "Ni", "GTH-HF-q18", 28, "fcc", 3.506, 160, 0.65, 0.97),
]
RPRIM = {"fcc": "0 0.5 0.5  0.5 0 0.5  0.5 0.5 0", "bcc": "-0.5 0.5 0.5  0.5 -0.5 0.5  0.5 0.5 -0.5"}
potential_file, out = os.path.abspath(sys.argv[1]), sys.argv[2]
converter = os.path.abspath("gth_soc_to_abinit_hgh.py")
os.makedirs(out, exist_ok=True)
os.chdir(out)

tasks = []
for tag, el, name, z, lattice, a_static, ecut, moment, first_scale in METALS:
    subprocess.run(["python3", converter, potential_file, el, name, str(z), f"{tag}.hgh"], check=True)
    zion = int(open(f"{tag}.hgh").read().split("\n")[1].split()[1])
    step = 0.02 if first_scale > 1 else 0.01
    acells = [f"3*{a_static * (first_scale + step * i):.4f} Angstrom" for i in range(9)]
    for soc in (False, True):
        variant = f"{'soc' if soc else 'nosoc'}_e{ecut}"
        os.makedirs(f"{tag}/{variant}", exist_ok=True)
        lines = [f"# {lattice} {tag} {name} PBE, {'SOC' if soc else 'no SOC'}, ecut {ecut} Ha, 20^3, Fermi-Dirac 1000 K"]
        lines += [f"acell{i + 1} {a}" for i, a in enumerate(acells)]
        lines += [f"rprim {RPRIM[lattice]}", "ntypat 1", f"znucl {z}", f'pseudos "../../{tag}.hgh"',
                  "natom 1", "typat 1", "xred 0 0 0", f"ecut {ecut}", "occopt 3", "tsmear 0.0031668",
                  f"kptopt {4 if soc and moment else 1}", "ngkpt 20 20 20", "nshiftk 1", "shiftk 0 0 0", "nstep 300",
                  "toldfe 1.0d-10", "getwfk -1", "chkprim 0", "paral_kgb 0"]
        if soc:
            lines += ["nspinor 2 so_psp 1", f"nband {zion + 14 + (zion % 2)}"]  # ABINIT: nband even with nspinor 2
        else:
            lines += [f"nband {zion // 2 + 8}"]
        if moment:
            lines += ["ndtset 10", "jdtset 10 1 2 3 4 5 6 7 8 9", f"acell10 {acells[4]}", "getwfk10 0", "getwfk1 10",
                      f"spinat 0 0 {moment}"]
            lines += (["nspden 4", "magconon10 2", "magcon_lambda10 0.05", "toldfe10 1.0d-6", "nstep10 40"] if soc
                      else ["nsppol 2", f"spinmagntarget10 {moment}"])
        else:
            lines += ["ndtset 9"]
        open(f"{tag}/{variant}/run.abi", "w").write("\n".join(lines) + "\n")
        tasks.append(os.path.abspath(f"{tag}/{variant}"))
open("tasks.txt", "w").write("\n".join(tasks) + "\n")
print(len(tasks), "tasks")
