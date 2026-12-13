#!/usr/bin/env python3
"""Replace the entries of chosen Ga q21 / Ge q22 / Te q24 sets in a BASIS_AUG_MOLOPT_GTH file by the refitted entries
(file of refit.basis blocks), written in the column style of the basis file (exponent width 10, coefficients width 11).

usage: insert_semicore_refits.py <BASIS_AUG_MOLOPT_GTH> <refit blocks file>
"""
import re
import sys

CHOSEN = [('Ga', f'aug-{s}-MOLOPT-GTH-q21-tier-{t}') for s, t in (('SZV', 2), ('DZVP', 1), ('DZVP', 2))] \
    + [('Ge', f'aug-{s}-MOLOPT-GTH-q22-tier-{t}') for s, t in (('SZV', 2), ('DZVP', 1), ('DZVP', 2))] \
    + [('Te', f'aug-{s}-MOLOPT-GTH-q24-tier-{t}') for s, t in (('DZVP', 1), ('DZVP', 2), ('TZVP', 1), ('TZVP', 2))]


def name_key(line):
    t = line.split()
    if len(t) > 1 and re.fullmatch(r'[A-Z][a-z]?', t[0]) and 'MOLOPT' in t[1]:
        return (t[0], t[1])
    return None


def refit_bodies(path):
    bodies, key = {}, None
    for line in open(path):
        if name_key(line):
            key = name_key(line)
            bodies[key] = []
        elif key and line.split() and not line.startswith('#'):
            bodies[key].append(line.split())
        else:
            key = None
    return bodies


def formatted(body):
    lines, i = [body[0][0]], 1
    for _ in range(int(body[0][0])):
        header = body[i]
        lines.append(' '.join(header))
        for row in body[i + 1:i + 1 + int(header[3])]:
            lines.append(f'{float(row[0]):10.6f}' + ''.join(f'{float(c):11.6f}' for c in row[1:]))
        i += 1 + int(header[3])
    assert i == len(body)
    return [l + '\n' for l in lines]


def main(basis_file, refit_file):
    refits = refit_bodies(refit_file)
    old = open(basis_file).readlines()
    new, i, replaced = [], 0, []
    while i < len(old):
        key = name_key(old[i])
        new.append(old[i])
        i += 1
        if key in CHOSEN:
            while i < len(old) and old[i].split() and not old[i].startswith('#') and not name_key(old[i]):
                i += 1
            new += formatted(refits[key])
            replaced.append(key)
    assert sorted(replaced) == sorted(CHOSEN), replaced
    open(basis_file, 'w').writelines(new)
    print('replaced', len(replaced), 'entries')


if __name__ == '__main__':
    main(*sys.argv[1:])
