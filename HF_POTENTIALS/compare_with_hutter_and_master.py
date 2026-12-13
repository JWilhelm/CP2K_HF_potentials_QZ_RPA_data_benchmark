#!/usr/bin/env python3
"""Compares every entry of the new data/HF_POTENTIALS with J. Hutter's HF/POTENTIAL (github.com/juerghutter/GTH) and with
data/HF_POTENTIALS of the current CP2K master. Numbers are compared, not text (Hutter writes GTH-HF-REV-q<n>, CP2K GTH-HF-q<n>).
Usage: compare_with_hutter_and_master.py <new HF_POTENTIALS> <Hutter HF/POTENTIAL> <master HF_POTENTIALS> > table.csv"""
import sys


def entries(path):
    """{(element, q): list of numbers} for every pseudopotential entry of a CP2K potential file"""
    result, lines = {}, open(path).read().splitlines()
    for i, line in enumerate(lines):
        if not line[:1].isalpha():
            continue
        element, names = line.split()[0], [w for w in line.split()[1:] if "-q" in w]
        if not names:
            continue
        name = names[0]
        body = []
        for following in lines[i + 1:]:
            if not following.strip() or following[:1].isalpha() or following[:1] == "#":
                break
            body += following.split()
        if body and body[0] != "NA":  # Hutter marks potentials without parameters with NA
            result[(element, name.split("-q")[-1])] = [float(x) for x in body]
    return result


new, hutter, master = (entries(p) for p in sys.argv[1:4])
print("element,q,same_as_hutter,max_abs_difference_to_hutter,in_current_master,same_as_current_master")
for (element, q), numbers in new.items():
    h, m = hutter.get((element, q)), master.get((element, q))
    dh = max(abs(a - b) for a, b in zip(numbers, h)) if h and len(h) == len(numbers) else None
    dm = max(abs(a - b) for a, b in zip(numbers, m)) if m and len(m) == len(numbers) else None
    print(f"{element},{q},{h is not None and dh == 0.0},{'' if dh is None else f'{dh:.3e}'},{m is not None},"
          f"{'' if m is None else dm == 0.0}")
