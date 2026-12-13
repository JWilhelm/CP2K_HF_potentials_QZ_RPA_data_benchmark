#!/usr/bin/env python3
"""Table of every QZ-RPA entry that this pull request adds or changes in data/BASIS_QZ_RPA, with the checks of each set:
contraction (counted from the entry), largest condition number of the overlap matrix S(k) over the real crystals of the element and the crystal where
it occurs, E_c loss of the contraction against the uncontracted primitives (free atom, RPA), primitives removed as dead.
The numbers are taken from CHANGES.md of the collected data updates (one row per change, the last row of an entry counts).
Usage: table_of_entries.py <new BASIS_QZ_RPA> <master BASIS_QZ_RPA> <CHANGES.md> > table_all_entries.csv"""
import re
import sys


def contraction(body):
    """'10s10p8d'-style count of the contracted functions per angular momentum of a basis entry"""
    counts, line = {}, 1
    for _ in range(int(body[0].split()[0])):
        words = [int(w) for w in body[line].split()]
        lmin, nexp, shells = words[1], words[3], words[4:]
        for l, n in enumerate(shells, start=lmin):
            counts[l] = counts.get(l, 0) + n
        line += 1 + nexp
    return "".join(f"{counts[l]}{'spdfghi'[l]}" for l in sorted(counts))


def entries(path):
    """{'El NAME': list of lines} of a CP2K basis file"""
    lines, result = open(path).read().splitlines(), {}
    for i, line in enumerate(lines):
        words = line.split()
        if len(words) >= 2 and line[:1].isalpha() and "QZ-RPA" in words[1]:
            end = next((j for j in range(i + 1, len(lines)) if lines[j][:1].isalpha() or lines[j][:1] == "#"), len(lines))
            result[f"{words[0]} {words[1]}"] = [l.strip() for l in lines[i + 1:end] if l.strip()]
    return result


new, master = entries(sys.argv[1]), entries(sys.argv[2])
rows = {}
for line in open(sys.argv[3]):
    cells = [c.strip() for c in line.split("|")]
    if len(cells) > 6 and cells[2] == "data/BASIS_QZ_RPA":
        rows[cells[3].split(" (")[0]] = (cells[4], cells[6])
print("entry,status,contraction,max_log10_cond_S_k,crystal_of_max_cond,E_c_loss_meV,dead_primitives_removed")
for name, body in new.items():
    if master.get(name) == body:
        continue
    status = "changed" if name in master else "added"
    change, test = rows.get(name, ("", ""))
    cond = re.search(r"10\^([0-9.]+) \(([^,;)]*)", test)
    loss = re.search(r"loss vs uncontracted ([0-9.]+) meV", test)
    dead = re.search(r"([0-9]+) dead primitive", test)
    print(f"{name},{status},{contraction(body)},{cond.group(1) if cond else ''},"
          f"{cond.group(2) if cond else ''},{loss.group(1) if loss else ''},{dead.group(1) if dead else 0}")
