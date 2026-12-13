#!/usr/bin/env python3
"""Read test of the data PR: one CP2K run per new or changed entry of BASIS_QZ_RPA, each a free atom with the basis set and
the GTH-HF potential it belongs to (QZ-RPA, QZ-RPA-DEC, QZ-RPA-METAL: alias GTH-HF; QZ-RPA-q<n>, QZ-RPA-DEC-q<n>: GTH-HF-q<n>),
atomic guess plus two SCF steps. Every new or changed potential of HF_POTENTIALS is used by at least one of these runs.
Usage: make_read_test_inputs.py <table_all_entries.csv of BASIS_QZ_RPA> <HF_POTENTIALS> <output folder>"""
import csv
import os
import re
import sys

table, potential_file, folder = sys.argv[1:4]
valence = {}  # (element, potential name) -> number of valence electrons
lines = open(potential_file).read().splitlines()
for i, line in enumerate(lines):
    if line[:1].isalpha():
        words = line.split()
        for name in words[1:]:
            valence[(words[0], name)] = sum(int(x) for x in lines[i + 1].split())
TEMPLATE = """&GLOBAL
  PROJECT {project}
  RUN_TYPE ENERGY
  PRINT_LEVEL LOW
&END GLOBAL
&FORCE_EVAL
  &DFT
    BASIS_SET_FILE_NAME ./BASIS_QZ_RPA
    POTENTIAL_FILE_NAME ./HF_POTENTIALS
    UKS {uks}
    MULTIPLICITY {multiplicity}
    &MGRID
      CUTOFF 400
      REL_CUTOFF 50
    &END MGRID
    &POISSON
      PERIODIC NONE
      PSOLVER MT
    &END POISSON
    &SCF
      SCF_GUESS ATOMIC
      MAX_SCF 2
      IGNORE_CONVERGENCE_FAILURE
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      ABC 9.0 9.0 9.0
      PERIODIC NONE
    &END CELL
    &COORD
      {element} 4.5 4.5 4.5
    &END COORD
    &KIND {element}
      BASIS_SET {basis}
      POTENTIAL {potential}
    &END KIND
  &END SUBSYS
&END FORCE_EVAL
"""
os.makedirs(folder, exist_ok=True)
for row in csv.DictReader(open(table)):
    element, basis = row["entry"].split()
    q = re.search(r"-q(\d+)$", basis)
    potential = f"GTH-HF-q{q.group(1)}" if q else "GTH-HF"
    electrons = valence[(element, potential)]
    project = f"{element}_{basis}"
    open(f"{folder}/{project}.inp", "w").write(TEMPLATE.format(
        project=project, element=element, basis=basis, potential=potential,
        uks="T" if electrons % 2 else "F", multiplicity=2 if electrons % 2 else 1))
    print(project)
