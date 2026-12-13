#!/usr/bin/env python3
"""Test 2 (all_elements_occupied.py, against ABINIT as in abinit_test2.py) for the entries of the data pull request
file (cp2k_data_updates data/BASIS_AUG_MOLOPT_GTH) that differ from the candidate file of test 2
(candidate_20261209): the same cells, inputs and windows, only the basis file changed. Dec 2026: only Fe
aug-SZV-MOLOPT-GTH-q16-tier-2 (refitted with bulk cells after test 2).

  prepare   copies the inputs of the candidate runs of these entries to datapr_<name>/ with the data-PR basis file
            (DATA_PR = copy of the data-PR file in OUT), writes manifest.json and run_0.sbatch
  evaluate  window errors against ABINIT -> results_windows_abinit.json
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import all_elements_occupied as occ  # noqa: E402
import abinit_test2 as abi  # noqa: E402

OUT = occ.E / 'data_pr_test2_20261212'
DATA_PR = OUT / 'BASIS_AUG_MOLOPT_GTH'


def entries_differing_from_candidate():
    def blocks(path):
        out, cur = {}, None
        for line in Path(path).read_text().splitlines():
            w = line.split()
            if not w or line.lstrip().startswith('#'):
                continue
            if len(w) >= 2 and w[0].isalpha() and w[0][0].isupper() and len(w[0]) <= 2 and not w[1][0] in '-0123456789.':
                cur = (w[0], w[1])
                out[cur] = []
            elif cur:
                out[cur].append(w)
        return out
    a, b = blocks(occ.CANDIDATE), blocks(DATA_PR)
    assert set(a) <= set(b)
    return sorted(k for k in a if a[k] != b[k])


def prepare():
    differing = entries_differing_from_candidate()
    runs = json.loads((occ.OUT / 'manifest.json').read_text())['runs']
    jobs = []
    for r in runs:
        if r['variant'].startswith('aug:') and (r['element'], r['basis']) in differing:
            wd = Path(r['workdir']).parent / ('datapr_' + Path(r['workdir']).name)
            inp = (Path(r['workdir']) / 'input.inp').read_text()
            assert str(occ.CANDIDATE) in inp
            wd.mkdir()
            (wd / 'input.inp').write_text(inp.replace(str(occ.CANDIDATE), str(DATA_PR)))
            jobs.append(dict(r, variant='datapr:' + r['basis'], workdir=str(wd)))
    (OUT / 'manifest.json').write_text(json.dumps(dict(runs=jobs), indent=1) + '\n')
    occ.write_job_scripts(jobs, OUT, 1)
    print('prepared', len(jobs), 'runs of', differing)


def evaluate():
    from multiprocessing import Pool
    abinit = {j['ref']: j for j in json.loads((abi.OUT / 'manifest.json').read_text())['runs']}
    refs = {(r['element'], r['q'], r['potential_file'], r['cell']): r['workdir']
            for r in json.loads((occ.OUT / 'manifest.json').read_text())['runs'] if r['variant'] == 'REF'}
    work = [(abinit[refs[(r['element'], r['q'], r['potential_file'], r['cell'])]], [r])
            for r in json.loads((OUT / 'manifest.json').read_text())['runs']]
    with Pool(int(os.environ['SLURM_CPUS_PER_TASK'])) as pool:
        rows = [x for part in pool.map(abi.evaluate_cell, work, chunksize=1) for x in part]
    (OUT / 'results_windows_abinit.json').write_text(json.dumps(dict(rows=rows), indent=1) + '\n')
    print(sum(r['status'] == 'OK' for r in rows), 'of', len(rows), 'runs OK')


if __name__ == '__main__':
    {'prepare': prepare, 'evaluate': evaluate}[sys.argv[1]]()
