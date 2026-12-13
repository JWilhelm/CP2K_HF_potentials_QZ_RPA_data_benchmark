#!/usr/bin/env python3
"""Test 2 of the semicore refits (Ga q21, Ge q22, Te q24): band rms error against ABINIT (meV) of the refitted entry
('semicore:' rows of semicore_test2_20261213) and of the published entry ('aug:' rows of test 2) in every cell and
window; per set the median over cells, the largest value, and how many cells got worse / better by more than 1 meV.

usage: compare_semicore_test2.py <test 2 results json> <semicore results json>
"""
import json
import statistics
import sys

WINDOWS = ('valence', 'occ20', 'cond2', 'cond5')


def main(test2, semicore):
    old = {(r['element'], r['basis'], r['cell']): r for r in json.load(open(test2))['rows'] if r['variant'].startswith('aug:')}
    new = json.load(open(semicore))['rows']
    print('runs OK:', sum(r['status'] == 'OK' for r in new), 'of', len(new))
    sets = sorted({(r['element'], r['basis']) for r in new})
    print(f"{'set':40s} {'window':8s} {'median old->new':>18s} {'max old->new':>18s} {'worse/better/cells':>20s}")
    for element, basis in sets:
        rows = [r for r in new if (r['element'], r['basis']) == (element, basis)]
        for w in WINDOWS:
            pairs = [(old[(element, basis, r['cell'])][w]['rms'], r[w]['rms']) for r in rows
                     if r['status'] == 'OK' and r[w]['rms'] is not None
                     and old[(element, basis, r['cell'])]['status'] == 'OK'
                     and old[(element, basis, r['cell'])][w]['rms'] is not None]
            if not pairs:
                continue
            a, b = zip(*pairs)
            worse = sum(y > x + 1 for x, y in pairs)
            better = sum(y < x - 1 for x, y in pairs)
            print(f"{element + ' ' + basis:40s} {w:8s} {statistics.median(a):8.1f} -> {statistics.median(b):6.1f}"
                  f" {max(a):8.1f} -> {max(b):6.1f} {worse:6d} / {better:3d} / {len(pairs):3d}")


if __name__ == '__main__':
    main(*sys.argv[1:])
