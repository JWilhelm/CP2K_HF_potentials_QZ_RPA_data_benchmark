#!/usr/bin/env python3
"""One line per element and candidate from check/<candidate>/<element>/errors.txt (check_candidates.py):
  ref     largest |dE|/target over the occupied and first virtual (U1) levels of Hutter's reference configuration (hf_ref;
          UZH criterion, 1 = at target; U2 levels are not a UZH criterion)
  ref_occ largest |dE|/target over the occupied levels of hf_ref
  virt    largest |dE|/target over the first virtual level (U1) per l of hf_ref (a ghost state shows up here, Ba 4f: 14 000)
  cat/pro largest |dE| (meV) of the occupied levels in the cation / promoted configuration
  pbe meV largest |dE| (meV) of the occupied levels in the configurations of Hutter's UZH PBE input (pbe_ref; only where
          they differ from the HF reference configuration)
Usage: summarize_checks.py <element> ...   (writes nothing, prints the table)
"""
import glob
import sys


def read(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or "FAILED" in line:
            continue
        w = line.split()
        rows.append(dict(set=w[0], occ=float(w[4]), kind=w[6], de=float(w[7]), ratio=float(w[8])))
    return rows


print(f"{'el':3s} {'candidate':18s} {'ref':>8s} {'ref_occ':>8s} {'virt':>8s} {'cat meV':>8s} {'pro meV':>8s} {'pbe meV':>8s}")
for element in sys.argv[1:]:
    for path in sorted(glob.glob(f"check/*/{element}/errors.txt")):
        rows = read(path)
        ref = [r for r in rows if r["set"] == "hf_ref"]
        occupied = lambda s: [abs(r["de"]) for r in rows if r["set"] == s and r["occ"] > 0] or [float("nan")]
        print(f"{element:3s} {path.split('/')[1]:18s} {max(r['ratio'] for r in ref if r['kind'] != 'U2'):8.2f} "
              f"{max(r['ratio'] for r in ref if r['occ'] > 0):8.2f} "
              f"{max([r['ratio'] for r in ref if r['kind'] == 'U1'] or [0]):8.2f} "
              f"{max(occupied('cation')):8.1f} {max(occupied('promote')):8.1f} {max(occupied('pbe_ref')):8.1f}")
