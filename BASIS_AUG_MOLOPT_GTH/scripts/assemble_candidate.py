#!/usr/bin/env python3
"""Candidate BASIS_AUG_MOLOPT_GTH: the October file with the entries of the nine refitted metals replaced by the
compact form of the best refit round per element and family (selection.json from best_vs_october.json, rounds with
higher mean band rms than October keep the October entry). The comment line with the PBE gap errors is rewritten."""
import json
import re
import sys
from pathlib import Path

E = Path('/scratch/hpc-prf-metdyn/eprop2d1_Jan/06_CP2K_development/072_c2db_ao_basis_optimization_20261022/os_aug_molopt_20261207')
OCTOBER = E / 'eval_all_elements/BASIS_AUG_MOLOPT_GTH'
NAMES = {'SZ2': ('SZV', 2), 'DZ1': ('DZVP', 1), 'DZ2': ('DZVP', 2), 'TZ1': ('TZVP', 1), 'TZ2': ('TZVP', 2)}


def short(uid):
    return re.sub(r'^\d', '', uid).rsplit('-', 1)[0]


def main(selection, out):
    sel = json.loads(Path(selection).read_text())
    lines = OCTOBER.read_text().splitlines()
    for key, choice in sel.items():
        if choice['round'] == 'october':
            continue
        element, family = key.split()
        kind, tier = NAMES[family]
        export = json.loads((E / 'refit_20261208' / choice['round'] / 'direct/export.json').read_text())['entries']
        new = Path(next(x['compact6'] for x in export if x['family'] == family)).read_text().splitlines()
        assert new[0].split()[0] == element and new[1].strip() == '1', (key, new[:2])
        head = [i for i, l in enumerate(lines) if re.match(rf'^{element}\s+aug-{kind}-MOLOPT-GTH-q\d+-tier-{tier}\s', l)]
        assert len(head) == 1, (key, head)
        i = head[0]
        n_sets = int(lines[i + 1])
        assert n_sets == 1, key
        nprim = int(lines[i + 2].split()[3])
        end = i + 3 + nprim
        assert len(new) == 3 + int(new[2].split()[3]), key
        gap_start = i - 1
        while lines[gap_start].startswith('# ') and not lines[gap_start].startswith('# PBE gap error'):
            gap_start -= 1
        assert lines[gap_start].startswith('# PBE gap error'), key
        items = [f"{short(u)} {g / 1000:+.3f}" for u, g in choice['gaps'].items()]
        gap_lines = ['# PBE gap error CP2K - ABINIT (eV): ' + '; '.join(items[:2])] + \
                    (['# ' + '; '.join(items[2:])] if items[2:] else [])
        lines[gap_start:end] = gap_lines + [lines[i]] + new[1:]
    Path(out).write_text('\n'.join(lines) + '\n')
    print('written', out)


if __name__ == '__main__':
    main(*sys.argv[1:])
