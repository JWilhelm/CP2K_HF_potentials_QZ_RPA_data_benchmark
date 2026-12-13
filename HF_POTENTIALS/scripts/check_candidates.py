#!/usr/bin/env python3
"""UZH check (uzh_check.run: Hutter's reference configuration, UZH PBE reference where it differs, cation, promoted) of every
candidate potential of this redo and of the two potentials it is compared with.
  published  Hutter's published potential (POTENTIAL_GTH_HF_REV); Al q11: none (Hutter's Al q3 is checked as Al@q3 in 0240)
  rpa0140    the potential of data/HF_POTENTIALS (0140 refits, ghost-free Ba of 0125, Al q11)
  <variant>  fit/<element>/<variant>/entry.txt of refit_redo.py
Writes check/<candidate>/<element>/errors.txt (format of uzh_check.py).
Usage: check_candidates.py <element> ...
"""
import glob
import os
import sys

import uzh_check
from gth_entries import read_entries

published = read_entries("POTENTIAL_GTH_HF_REV")
for element in sys.argv[1:]:
    name = uzh_check.potential_name(element)
    files = {"rpa0140": "HF_POTENTIALS"}
    if (element, uzh_check.potential_name(element, published=True)) in published and element != "Al":
        os.makedirs("check", exist_ok=True)
        path = f"check/published_{element}.pot"
        lines = published[(element, uzh_check.potential_name(element, published=True))]
        open(path, "w").write(f"{element} {name}\n" + "\n".join(lines) + "\n#\n")
        files["published"] = path
    for entry in glob.glob(f"fit/{element}/*/entry.txt"):
        files[entry.split("/")[2]] = entry
    for candidate, path in files.items():
        uzh_check.POTENTIALS = path
        os.environ["UZH_TOP"] = f"check/{candidate}"
        uzh_check.run(element)
        print(element, candidate, "checked", flush=True)
