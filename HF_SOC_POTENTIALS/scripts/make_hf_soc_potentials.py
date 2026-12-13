"""Write HF_SOC_POTENTIALS in the layout of CP2K's data/GTH_SOC_POTENTIALS.

Every entry of HF_POTENTIALS is copied with its name, aliases and all lines unchanged; the
pseudopotential entries get "SOC" behind the projector count and the spin-orbit coefficients
k_ij below the h_ij of every l > 0 projector. The k_ij are read from the fits
soc_fit/<El>[-q<n>]/result.json (soc_fit.py); pseudopotentials with only s projectors
(H, He, Li, Be) get the SOC marker alone; projectors without fitted k (f projectors: no f shell
in the fit configurations) get k = 0. All-electron entries are copied unchanged.

Usage: python3 make_hf_soc_potentials.py HF_POTENTIALS soc_fit header.txt > HF_SOC_POTENTIALS
"""
import glob
import json
import sys


def split_entries(lines):
    """Return the header (lines before the first entry) and a list of entries (lists of lines)."""
    header, entries = [], []
    for line in lines:
        starts_entry = line[:1].isalpha()
        if starts_entry:
            entries.append([line])
        elif entries and not line.startswith("#"):
            entries[-1].append(line)
        elif entries:
            entries.append([line])  # comment line between entries, kept as its own block
        else:
            header.append(line)
    return header, entries


def projector_blocks(entry):
    """Projector count line index and [(l, first line, n)] of a GTH pseudopotential entry."""
    nprj_line = 3
    nprj = int(entry[nprj_line].split()[0])
    blocks, i = [], nprj_line + 1
    for l in range(nprj):
        n = int(entry[i].split()[1])
        blocks.append((l, i, n))
        i += n
    return nprj_line, blocks


def fitted_coefficients(fit_dir):
    """k_ij upper-triangle rows of every l > 0 projector, keyed by (element, potential name), from result.json files."""
    k_by_name = {}
    for path in glob.glob(f"{fit_dir}/*/result.json"):
        fit = json.load(open(path))
        k_by_name[(fit["element"], fit["potential"])] = {
            int(l): [m[i][i:] for i in range(len(m))] for l, m in fit["k_fit"].items()}
    return k_by_name


def main():
    scalar = open(sys.argv[1]).read().splitlines()
    header = open(sys.argv[3]).read().splitlines()
    _, scalar_entries = split_entries(scalar)
    k_by_name = fitted_coefficients(sys.argv[2])

    out = list(header)
    used = set()
    for e in scalar_entries:
        if not e[0][:1].isalpha() or len(e) < 4 or "-AE" in e[0].split()[1]:
            out.extend(e)
            continue
        element, name = e[0].split()[:2]
        k = k_by_name.get((element, name), {})
        used.add((element, name))
        nprj_line, blocks = projector_blocks(e)
        new = e[:nprj_line] + [e[nprj_line] + "  SOC"]
        for l, first, n in blocks:
            h_lines = e[first:first + n]
            new.extend(h_lines)
            if l > 0:
                rows = k.get(l, [[0.0] * (n - i) for i in range(n)])
                for i, row in enumerate(rows):
                    pad = len(h_lines[i]) - 20 * (n - i)
                    new.append(" " * pad + "".join(f"{v:20.14f}" for v in row))
        out.extend(new)
    missing = set(k_by_name) - used
    assert not missing, missing
    print("\n".join(out))


main()
