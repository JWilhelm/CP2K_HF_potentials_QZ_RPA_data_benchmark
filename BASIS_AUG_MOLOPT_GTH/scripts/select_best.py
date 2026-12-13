#!/usr/bin/env python3
"""October sets (results.json, kscf, 4 materials per element) vs. the best refit round per element and family
(refit_audits.txt: run family uid gap_meV rms_meV ref_rms_meV from refit_direct.py audit)."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FAMILIES = ['SZ2', 'DZ1', 'DZ2', 'TZ1', 'TZ2']
october = defaultdict(dict)
for row in json.load(open(HERE / 'results.json'))['rows']:
    if row['mesh'] == 'kscf':
        october[(row['element'], row['basis'])][row['uid']] = (1e3 * row['gap_error_ev'], 1e3 * row['band_rms_window_ev'])
refit = defaultdict(dict)
for line in open(HERE / 'refit_audits.txt'):
    run, family, uid, gap, rms, ref = line.split()
    refit[(run.split('_')[0], run, family)][uid] = (float(gap), float(rms), float(ref))
out = {}
for element in sorted({k[0] for k in october}):
    for family in FAMILIES:
        old = october[(element, family)]
        ref = october[(element, 'REF')]
        rounds = {run: v for (el, run, fam), v in refit.items() if el == element and fam == family and set(v) == set(old)}
        best = min(rounds, key=lambda r: np.mean([v[1] for v in rounds[r].values()])) if rounds else None
        uids = sorted(old)
        out[f'{element} {family}'] = dict(uids=uids, october=[old[u][1] for u in uids], october_gap=[old[u][0] for u in uids],
                                         reference=[ref[u][1] for u in uids], best_round=best,
                                         best=[rounds[best][u][1] for u in uids] if best else None,
                                         best_gap=[rounds[best][u][0] for u in uids] if best else None,
                                         rounds={r: [rounds[r][u][1] for u in uids] for r in rounds})
        b = out[f'{element} {family}']
        print(f"{element:2s} {family}  Oct {np.mean(b['october']):6.1f}  best {np.mean(b['best']) if best else float('nan'):6.1f} ({best})  REF {np.mean(b['reference']):5.1f}")
json.dump(out, open(HERE / 'best_vs_october.json', 'w'), indent=1)
