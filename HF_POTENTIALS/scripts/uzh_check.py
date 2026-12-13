#!/usr/bin/env python3
"""UZH-criteria check of the GTH-HF potentials of the RPA runs (one potential per element, the QZ-RPA choice of 0088).

For every element CP2K ATOM (Hartree-Fock, DKH(3), geometrical GTO bases, BARRIER 200/4/12, exactly the input of Hutter's
repository github.com/juerghutter/GTH, folder HF/<element>/q<n>/<element>.inp) evaluates the potential once (POWELL
MAX_FUN 1) and prints the errors of the pseudo-atom eigenvalues dE and of the charge outside the node radius dCharge
against the all-electron atom. Targets (Hutter, mail of 8 Dec 2026, = the POWELL section of every HF input): semicore
3 meV, valence 0.3 meV, virtual 3 meV.

Configuration sets per element:
  hf_ref   the configurations of Hutter's HF input (the ones the potential was fitted to);
  pbe_ref  the configurations of the UZH PBE input of the same valence (where they differ: reference configuration of
           the later UZH protocol, changed for some transition metals);
  cation   hf_ref with one electron removed from the highest occupied shell (transferability);
  promote  hf_ref with one electron moved from the outermost s shell to the open d shell (d-block: s2 d(n) -> s1 d(n+1),
           the configuration of Cr, Cu, Nb, Mo, Ru, Rh, Ag, Pt, Au atoms and of d-metal crystals) or else to the lowest
           p shell above it (s2 p(m) -> s1 p(m+1)).
No input of Hutter for Al q11 (small core refitted in 0140): his HF Al q3 input with CORE [He] (2s2 2p6 semicore).

Usage: uzh_check.py <element>[@pub] ...   (writes uzh[_pub]/<element>/<set>/atom.{inp,out} and .../errors.txt)
"""
import os
import re
import subprocess
import sys

from gth_entries import read_entries

CP2K = os.environ.get("CP2K", "cp2k.psmp")  # CP2K binary; CP2K_DATA_DIR from the environment
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
REPO = "juerghutter_GTH"
POTENTIALS = os.environ.get("UZH_POTENTIALS", "HF_POTENTIALS")  # data/HF_POTENTIALS of the CP2K master; trial refits: other file
PUBLISHED = "POTENTIAL_GTH_HF_REV"  # Hutter's published potentials (names GTH-HF-REV-q<n>) for the elements refitted in HF_POTENTIALS
TARGET_EV = {"SC": 0.003, "VA": 0.0003, "U1": 0.003, "U2": 0.003}

# potential of the RPA runs per element (0088 qz_rpa_status.txt; rev2 = 0140 refits, Ba rev2 of 0125, Al small core q11)
VALENCE = {"B": 3, "C": 4, "N": 5, "O": 6, "F": 7, "Ne": 8, "Na": 9, "Mg": 10, "Al": 11, "Si": 4, "P": 5, "S": 6, "Cl": 7,
           "Ar": 8, "K": 9, "Ca": 10, "Sc": 11, "Ti": 12, "V": 13, "Cr": 14, "Mn": 15, "Fe": 16, "Co": 17, "Ni": 18,
           "Cu": 19, "Zn": 20, "Ga": 21, "Ge": 22, "As": 5, "Se": 6, "Br": 7, "Kr": 8, "Rb": 9, "Sr": 10, "Y": 11,
           "Zr": 12, "Nb": 13, "Mo": 14, "Tc": 15, "Ru": 16, "Rh": 17, "Pd": 18, "Ag": 19, "Cd": 20, "In": 21, "Sn": 22,
           "Sb": 5, "Te": 6, "I": 7, "Xe": 8, "Cs": 9, "Ba": 10, "Hf": 12, "Ta": 13, "W": 14, "Re": 15, "Os": 16,
           "Ir": 17, "Pt": 18, "Au": 19, "Hg": 20, "Tl": 21, "Pb": 22, "Bi": 5, "Po": 6, "At": 7, "Rn": 8}
REV2 = {"Ca", "Cs", "Ba", "Cd", "Hg", "In", "Sn", "Sb", "I", "Po", "At", "Bi", "Ta", "Al"}


def potential_name(element, published=False):
    return f"GTH-HF-REV-q{VALENCE[element]}" if published else f"GTH-HF-q{VALENCE[element]}"


def potential_block(element, published=False):
    lines = read_entries(PUBLISHED if published else POTENTIALS)[(element, potential_name(element, published))]
    return "\n".join(lines), int(lines[2].split()[0]) - 1  # block, highest projector l


def active(text, key):
    return [line.split(None, 1)[1].strip() for line in text.splitlines()
            if line.strip().startswith(key) and not line.strip().startswith("#")]


def cation(configuration):
    """Remove one electron from the last shell with electrons (s, p of the outermost n before d/f)."""
    tokens = configuration.split()
    shells = [(i, re.fullmatch(r"(\d+)([spdf])([\d.]+)", t)) for i, t in enumerate(tokens)]
    shells = [(i, m) for i, m in shells if m and float(m.group(3)) > 0]
    i, m = max(shells, key=lambda x: (int(x[1].group(1)) + (0.7 if x[1].group(2) == "d" else 0), x[0]))
    occupation = float(m.group(3)) - 1
    tokens[i] = f"{m.group(1)}{m.group(2)}{occupation:g}" if occupation > 0 else ""
    return " ".join(t for t in tokens if t)


def promote(configuration):
    """Move one electron from the highest-n s shell to the d shell with n - 1 if it is listed (d-block), else to the p
    shell with the same n (added if absent)."""
    tokens = configuration.split()
    shells = {}
    for i, t in enumerate(tokens):
        m = re.fullmatch(r"(\d+)([spdf])([\d.]+)", t)
        if m:
            shells[(int(m.group(1)), m.group(2))] = (i, float(m.group(3)))
    n_s = max(n for n, l in shells if l == "s" and shells[(n, l)][1] > 0)
    i_s, o_s = shells[(n_s, "s")]
    target = (n_s - 1, "d") if (n_s - 1, "d") in shells and shells[(n_s - 1, "d")][1] < 10 else (n_s, "p")
    tokens[i_s] = f"{n_s}s{o_s - 1:g}"
    if target in shells:
        i_t, o_t = shells[target]
        tokens[i_t] = f"{target[0]}{target[1]}{o_t + 1:g}"
    else:
        tokens.append(f"{target[0]}{target[1]}1")
    return " ".join(t for t in tokens if not re.fullmatch(r"\d+[spdf]0", t))


def atom_input(template, element, configurations, block, lmax):
    """Hutter's input with the given configurations, the potential block, MAX_FUN 1 and highest l = projector l."""
    text = re.sub(r"^\s*#?\s*ELECTRON_CONFIGURATION.*\n", "", template, flags=re.M)
    text = re.sub(r"^\s*#*\s*WEIGHT_ELECTRON_CONFIGURATION.*\n", "", text, flags=re.M)
    text = re.sub(r"(\s*RUN_TYPE .*\n)", r"\1" + "".join(f"  ELECTRON_CONFIGURATION {c}\n" for c in configurations),
                  text, count=1)
    text = re.sub(r"&GTH_POTENTIAL.*?&END", f"&GTH_POTENTIAL\n{block}\n    &END", text, count=1, flags=re.S)
    text = re.sub(r"MAX_FUN\s+\d+", "MAX_FUN 1", text)
    old = int(re.search(r"MAX_ANGULAR_MOMENTUM\s+(\d+)", text).group(1))
    text = re.sub(r"MAX_ANGULAR_MOMENTUM\s+\d+", f"MAX_ANGULAR_MOMENTUM {max(old, lmax)}", text)
    text = re.sub(r"METHOD_TYPE\s+\S+", "METHOD_TYPE HARTREE-FOCK", text)
    return text


def error_table(path):
    """[(configuration number, l, n, occupation, eps, kind, dE, dCharge)] of 'Final errors of target values'."""
    text = open(path).read()
    if "Final errors of target values" not in text:
        raise RuntimeError(f"{path}: no error table (CP2K ATOM failed)")
    out, config = [], 0
    for line in text.split("Final errors of target values")[-1].splitlines():
        if "Reference configuration" in line or "Configuration" in line and "Method" in line:
            config = int(re.search(r"configuration\s+(\d+)", line, re.I).group(1))
        m = re.match(r"^\s+(\d)\s+(\d+)\s+([\d.]+)\s+(-?[\d.]+)\s+(SC|VA|U1|U2)\s*(-?[\d.]+)\[..\]\s+(-?[\d.]+)\[", line)
        if m:
            l, n, occ, eps, kind, de, dq = m.groups()
            out.append((config, int(l), int(n), float(occ), float(eps), kind, float(de), float(dq)))
    return out


def run(argument):
    """argument: element, or element@pub for Hutter's published potential of a rev2 element (folder uzh_pub/)."""
    element, published = argument.split("@")[0], argument.endswith("@pub")
    top = os.environ.get("UZH_TOP", "uzh_pub" if published else "uzh")
    q = VALENCE[element]
    hf_input = f"{REPO}/HF/{element}/q{q}/{element}.inp"
    pbe_input = f"{REPO}/PBE/{element}/q{q}/{element}.inp"
    if element == "Al" and q == 11:
        hf_input = f"{REPO}/HF/Al/q3/Al.inp"
        pbe_input = None
        template = re.sub(r"(\n\s*CORE\s+).*", r"\1[He]", open(hf_input).read(), count=1)
    else:
        template = open(hf_input).read()
    block, lmax = potential_block(element, published)
    sets = {"hf_ref": active(template, "ELECTRON_CONFIGURATION")}
    if pbe_input and os.path.exists(pbe_input):
        pbe = active(open(pbe_input).read(), "ELECTRON_CONFIGURATION")
        if pbe != sets["hf_ref"]:
            sets["pbe_ref"] = pbe
    sets["cation"] = [cation(sets["hf_ref"][0])]
    sets["promote"] = [promote(sets["hf_ref"][0])]
    lines = [f"# {element} {potential_name(element, published)}  input {hf_input}",
             "# set config l n occupation eps(eV) kind dE(meV) dE/target dCharge"]
    for name, configurations in sets.items():
        folder = f"{top}/{element}/{name}"
        os.makedirs(folder, exist_ok=True)
        open(f"{folder}/atom.inp", "w").write(atom_input(template, element, configurations, block, lmax))
        subprocess.run([CP2K, "-i", "atom.inp", "-o", "atom.out"], cwd=folder, env=ENV,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lines.append(f"# {name}: " + " | ".join(configurations))
        try:
            for c, l, n, occ, eps, kind, de, dq in error_table(f"{folder}/atom.out"):
                lines.append(f"{name:8s} {c:2d} {l} {n} {occ:6.2f} {eps:14.6f} {kind} {1000*de:10.3f} "
                             f"{abs(de)/TARGET_EV[kind]:8.2f} {dq:10.6f}")
        except RuntimeError as error:
            lines.append(f"{name:8s} FAILED {error}")
    open(f"{top}/{element}/errors.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    for element in sys.argv[1:]:
        run(element)
