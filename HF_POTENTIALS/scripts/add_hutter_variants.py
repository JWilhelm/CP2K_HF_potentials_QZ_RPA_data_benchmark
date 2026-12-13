#!/usr/bin/env python3
"""Add Hutter's further GTH-HF-q<n> potentials (0241, 11/12 Dec 2026: Jan, all pseudopotential variants) to data/HF_POTENTIALS:
each entry copied unchanged from Hutter's file (GTH-HF-REV-q<n> of POTENTIAL_GTH_HF_REV_hutter_0088 = gth-hf-rev.dat of
0088 = HF/POTENTIAL of github.com/juerghutter/GTH), renamed GTH-HF-q<n>, inserted after the last entry of its element.
Usage: add_hutter_variants.py <HF_POTENTIALS> <Hutter file> <list: element q per line>"""
import sys

path, hutter_path, list_path = sys.argv[1:4]


def entries(lines):
    """[(element, name, first line index, end index)] of the entries (header line up to the next '#' or header line)"""
    result = []
    for i, line in enumerate(lines):
        if line[:1].isalpha():
            end = next((j for j in range(i + 1, len(lines)) if lines[j][:1].isalpha() or lines[j][:1] == "#"), len(lines))
            words = line.split()
            result.append((words[0], words[1], i, end))
    return result


hutter = open(hutter_path).read().splitlines()
hutter_entries = {(e, n): hutter[i + 1:end] for e, n, i, end in entries(hutter)}
lines = open(path).read().splitlines()
for element, q in (line.split()[:2] for line in open(list_path) if line.strip()):
    body = hutter_entries[(element, f"GTH-HF-REV-q{q}")]
    assert body and body[0].strip() != "NA", (element, q)
    present = [(e, n, i, end) for e, n, i, end in entries(lines) if e == element]
    assert present and all(n != f"GTH-HF-q{q}" for _, n, _, _ in present), (element, q)
    end = present[-1][3]  # the '#' line after the element's last entry
    lines[end + 1:end + 1] = [f"{element} GTH-HF-q{q}"] + body + ["#"]
open(path, "w").write("\n".join(lines) + "\n")
