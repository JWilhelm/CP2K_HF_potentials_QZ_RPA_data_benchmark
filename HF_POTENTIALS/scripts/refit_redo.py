#!/usr/bin/env python3
"""Atom-only refit of one GTH-HF pseudopotential the way J. Hutter fits them (github.com/juerghutter/GTH, HF/<El>/q<n>).

CP2K ATOM PSEUDOPOTENTIAL_OPTIMIZATION, Hartree-Fock, DKH(3), Hutter's own HF input of the element (bases, confinement,
POWELL targets and weights, MAX_INIT), started from Hutter's published parameters (POTENTIAL_GTH_HF_REV). No molecules
enter the fit. Variants:
  hutter     Hutter's input unchanged (his reference configuration only), MAX_FUN max(his, 500)
  hutter0140 the same, started from the 0140 refit of data/HF_POTENTIALS (is Hutter's published a lower minimum?)
  multi<w>   reference configuration with weight <w> plus cation and promoted configuration (uzh_check.cation/promote)
             with weight 1, WEIGHT_DELTA_ENERGY 10 (as Hutter's multi-configuration UZH PBE inputs of Ca, Cr, Co, F, Pd, Rh, Ru, Zn)
  hutter_pbe_configs  Hutter's HF input with the active ELECTRON_CONFIGURATION, WEIGHT_ELECTRON_CONFIGURATION and
             WEIGHT_DELTA_ENERGY lines of his UZH PBE input of the same valence (PBE/<El>/q<n>); a weight line whose count
             does not match the active configurations (Ca q10: two weights, one active configuration) is left out
Ba: MAX_ANGULAR_MOMENTUM 3, so the 4f virtual state enters the fit (Hutter's published Ba binds a spurious 4f state),
    start = the ghost-free Ba of data/HF_POTENTIALS (Hutter's s, p, d channels, f projector replaced).
Al q11 (no potential of Hutter): his Al q3 input with CORE [He], start = Al q11 of data/HF_POTENTIALS; variant hutterMg
    starts from Hutter's Mg q10 (same projector form, Mg reaches the UZH targets) with Al's electron count; variant hutter2p
    adds a second p projector (h_22 = h_12 = 0 at the start; one p projector cannot fit both the 2p semicore and the 3p
    valence level); hutter2pB / hutter2pC the same from the converged one-p-projector fit fit/Al/hutter_it6 with
    h_12 = 0.02, h_22 = +0.2 / -0.2 Ha and STEP_SIZE 0.01 (the zero start of hutter2p stops at a 6x higher cost; Powell
    does not move a parameter that starts at exactly 0).
<variant>_it<k>: the same fit started again from the result of the previous run (k = 2: <variant>, else <variant>_it<k-1>),
    as Hutter reruns his fits until the cost no longer falls.
Writes fit/<element>/<variant>/{atom.inp,atom.out,GTH-PARAMETER,entry.txt}.
Usage: refit_redo.py <element> <variant>
"""
import os
import re
import subprocess
import sys

from uzh_check import CP2K, ENV, REPO, VALENCE, active, atom_input, cation, potential_block, potential_name, promote

element, run = sys.argv[1], sys.argv[2]
variant, _, k = run.partition("_it")
q = VALENCE[element]
if element == "Al":
    template = re.sub(r"(\n\s*CORE\s+).*", r"\1[He]", open(f"{REPO}/HF/Al/q3/Al.inp").read(), count=1)
    block, lmax = potential_block(element)
    if variant in ("hutter2pB", "hutter2pC"):
        block = "\n".join(open("fit/Al/hutter_it6/GTH-PARAMETER").read().strip().splitlines()[1:])
    if variant in ("hutter2p", "hutter2pB", "hutter2pC"):
        lines = block.splitlines()
        r_p, n_p, h_p = lines[4].split()
        h_12, h_22 = {"hutter2p": ("0.0", "0.0"), "hutter2pB": ("0.02", "0.2"), "hutter2pC": ("0.02", "-0.2")}[variant]
        lines[4] = f"    {r_p}       2    {h_p}    {h_12}\n" + " " * 51 + h_22
        block = "\n".join(lines)
    if variant == "hutterMg":
        block = "\n".join(["    4    7    0    0"] + potential_block("Mg", published=True)[0].splitlines()[1:])
else:
    template = open(f"{REPO}/HF/{element}/q{q}/{element}.inp").read()
    block, lmax = potential_block(element, published=element != "Ba" and variant != "hutter0140")
if element == "Ba":
    lmax = 3
if k:
    previous = variant if k == "2" else f"{variant}_it{int(k) - 1}"
    block = "\n".join(open(f"fit/{element}/{previous}/GTH-PARAMETER").read().strip().splitlines()[1:])
reference = active(template, "ELECTRON_CONFIGURATION")[0]
max_fun = max(int(re.search(r"MAX_FUN\s+(\d+)", template).group(1)), 500)
pbe_weight_lines = []
if variant in ("hutter", "hutter0140", "hutterMg", "hutter2p", "hutter2pB", "hutter2pC"):
    configurations, weights = [reference], None
elif variant == "hutter_pbe_configs":
    pbe = open(f"{REPO}/PBE/{element}/q{q}/{element}.inp").read()
    configurations, weights = active(pbe, "ELECTRON_CONFIGURATION"), None
    for key in ("WEIGHT_ELECTRON_CONFIGURATION", "WEIGHT_DELTA_ENERGY"):
        for value in active(pbe, key):
            if key == "WEIGHT_DELTA_ENERGY" or len(value.split()) == len(configurations):
                pbe_weight_lines.append(f"     {key} {value}\n")
else:
    configurations = [reference, cation(reference), promote(reference)]
    weights = [float(variant[len("multi"):]), 1.0, 1.0]
text = atom_input(template, element, configurations, block, lmax)
text = re.sub(r"MAX_FUN 1\b", f"MAX_FUN {max_fun}", text)
if variant in ("hutter2pB", "hutter2pC"):
    text = re.sub(r"STEP_SIZE\s+[\d.eE+-]+", "STEP_SIZE 0.01", text, count=1)
if pbe_weight_lines:
    text = re.sub(r"(\s*&POWELL\s*\n)", lambda m: m.group(1) + "".join(pbe_weight_lines), text, count=1)
if weights:
    text = re.sub(r"(\s*&POWELL\s*\n)", r"\1     WEIGHT_ELECTRON_CONFIGURATION " + " ".join(f"{w:g}" for w in weights)
                  + "\n     WEIGHT_DELTA_ENERGY 10.0\n", text, count=1)
work = f"fit/{element}/{run}"
os.makedirs(work, exist_ok=True)
open(f"{work}/atom.inp", "w").write(text)
subprocess.run([CP2K, "-i", "atom.inp", "-o", "atom.out"], cwd=work, env=ENV, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL)
parameters = open(f"{work}/GTH-PARAMETER").read().strip().splitlines()
open(f"{work}/entry.txt", "w").write(f"{element} {potential_name(element)}\n" + "\n".join(parameters[1:]) + "\n#\n")
print(element, run, "configurations:", " | ".join(configurations), "weights", weights)
