#!/usr/bin/env python3
"""Table of all test cases of the BASIS_AUG_MOLOPT_GTH entries of Fe, Co, Ni, Ru, Rh, Pd, Re, Ir, Os: band rms error
against ABINIT (meV) with the entry of the current CP2K master and with the entry of this data update.

usage: make_table.py <data update file data/BASIS_AUG_MOLOPT_GTH> <current CP2K master file> [results folder]

Tests (results/):
  C2DB layers  four C2DB layer materials per metal (the fit materials), 4x4x1 k mesh, conduction window of
               eval_all_elements.reference_window (c2db_best_vs_october.json, c2db_selection.json; Fe aug-SZV tier 2
               refitted with bulk cells: c2db_fe_aug_szv_tier2_bulk_refit_audit.json)
  test 2       the ten ACWF verification cells and every experimental crystal containing the metal
               (all_elements_occupied.py), windows valence (VBM - 5 eV), occ20 (all occupied down to VBM - 20 eV),
               cond2 / cond5 (lowest unoccupied state + 2 / 5 eV) (test2_results_windows_abinit.json; entries that
               differ from the candidate file of test 2: data_pr_test2_results_windows_abinit.json)
"""
import csv
import json
import re
import sys
from pathlib import Path

METALS = ('Fe', 'Co', 'Ni', 'Ru', 'Rh', 'Pd', 'Re', 'Ir', 'Os')
FAMILY = {('SZV', '2'): 'SZ2', ('DZVP', '1'): 'DZ1', ('DZVP', '2'): 'DZ2', ('TZVP', '1'): 'TZ1', ('TZVP', '2'): 'TZ2'}
WINDOWS = ('valence', 'occ20', 'cond2', 'cond5')


def entries(path):
    """{(element, name): numbers of the entry} of the metals in a basis file."""
    lines, out = Path(path).read_text().splitlines(), {}
    for i, line in enumerate(lines):
        m = re.match(rf'^({"|".join(METALS)})\s+(aug-\S+-tier-\d)\s', line + ' ')
        if m:
            j, body = i + 2, []
            for _ in range(int(lines[i + 1])):
                n = int(lines[j].split()[3])
                body += ' '.join(lines[j:j + 1 + n]).split()
                j += 1 + n
            out[(m[1], m[2])] = body
    return out


def main(data_update, master, results=Path(__file__).resolve().parents[1] / 'results'):
    results = Path(results)
    new, old = entries(data_update), entries(master)
    cand = entries(results / 'BASIS_AUG_MOLOPT_GTH.candidate_20261209')
    test2 = json.loads((results / 'test2_results_windows_abinit.json').read_text())['rows']
    test2_pr = json.loads((results / 'data_pr_test2_results_windows_abinit.json').read_text())['rows']
    c2db = json.loads((results / 'c2db_best_vs_october.json').read_text())
    selection = json.loads((results / 'c2db_selection.json').read_text())
    fe_bulk = {r['uid']: 1000 * r['band_rms_window_ev'] for r in
               json.loads((results / 'c2db_fe_aug_szv_tier2_bulk_refit_audit.json').read_text())['rows']
               if r['form'] == 'compact6'}
    rows = []
    for (element, name) in sorted(new, key=lambda k: (METALS.index(k[0]), k[1])):
        status = ('added' if (element, name) not in old else
                  'unchanged' if new[(element, name)] == old[(element, name)] else 'refitted')
        assert status == 'unchanged' or new[(element, name)] == cand.get((element, name)) or \
            (element, name) == ('Fe', 'aug-SZV-MOLOPT-GTH-q16-tier-2'), (element, name)

        def test2_rows(variant, source=test2):
            return {r['cell']: r for r in source if r['element'] == element and r['variant'] == variant}

        # test 2: the master entry is the 'master:' run where the candidate changed it, else the candidate run
        ref = {r['cell']: r for r in test2 if r['element'] == element and r['variant'] == 'REF'}
        changed_in_candidate = (element, name) in old and cand.get((element, name)) != old[(element, name)]
        t_old = test2_rows(('master:' if changed_in_candidate else 'aug:') + name) if status != 'added' else {}
        t_new = test2_rows('datapr:' + name, test2_pr) if new[(element, name)] != cand.get((element, name)) \
            else test2_rows('aug:' + name)
        for cell in sorted(ref):
            kind = 'ACWF bulk' if cell.startswith('acwf-') else 'experimental crystal'
            for w in WINDOWS:
                def value(r):
                    if r is None:
                        return ''
                    return f"{r[w]['rms']:.1f}" if r['status'] == 'OK' and r[w]['rms'] is not None else r['status']
                rows.append(dict(element=element, basis_set=name, entry=status, test=f'test 2, {kind}',
                                 system=cell.removeprefix('acwf-').removeprefix('exp-'), window=w,
                                 rms_current_master_meV=value(t_old.get(cell)) if status != 'added' else 'not in CP2K',
                                 rms_data_update_meV=value(t_new.get(cell)), rms_large_reference_basis_meV=value(ref[cell])))
        # C2DB layers
        kind, tier = re.match(r'aug-(\w+)-MOLOPT-GTH-q\d+-tier-(\d)', name).groups()
        key = f'{element} {FAMILY.get((kind, tier), "")}'
        if key not in c2db:
            continue
        d = c2db[key]
        if status == 'unchanged':
            c_new = d['october']
        elif (element, name) == ('Fe', 'aug-SZV-MOLOPT-GTH-q16-tier-2'):
            c_new = [fe_bulk[u] for u in d['uids']]
        else:
            c_new = d['rounds'][selection[key]['round']]
        for i, uid in enumerate(d['uids']):
            rows.append(dict(element=element, basis_set=name, entry=status, test='C2DB layer (4x4x1)',
                             system=re.sub(r'^\d', '', uid).rsplit('-', 1)[0], window='CBM + window',
                             rms_current_master_meV=f"{d['october'][i]:.1f}" if status != 'added' else 'not in CP2K',
                             rms_data_update_meV=f'{c_new[i]:.1f}', rms_large_reference_basis_meV=f"{d['reference'][i]:.1f}"))
    out = Path(__file__).resolve().parents[1] / 'table_all_test_cases.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('wrote', out, len(rows), 'rows')


if __name__ == '__main__':
    main(*sys.argv[1:])
