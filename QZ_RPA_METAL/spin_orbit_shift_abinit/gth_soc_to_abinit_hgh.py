"""Writes an ABINIT pseudopotential file (pspcod 10, HGH with spin-orbit k_ij) from an entry of CP2K's
data/GTH_SOC_POTENTIALS, so that ABINIT and CP2K use identical numbers.

usage: python gth_soc_to_abinit_hgh.py <GTH_SOC_POTENTIALS> <element> <potential name> <Z> <output file>
"""
import sys

potential_file, element, name, z_atom, out_name = sys.argv[1:6]
lines = open(potential_file).read().splitlines()
start = next(i for i, l in enumerate(lines) if l.split()[:1] == [element] and name in l.split()[1:])
body = []
for l in lines[start + 1:]:
    if l.startswith("#") or (l.split() and l.split()[0].isalpha()):
        break
    body.append(l.split())
n_elec = [int(x) for x in body[0]]
z_ion = sum(n_elec)
r_loc, n_c = float(body[1][0]), int(body[1][1])
c_loc = [float(x) for x in body[1][2:2 + n_c]]
n_nonloc = int(body[2][0])
assert body[2][1:] == ["SOC"], "entry has no SOC terms"
row = 3
channels = []
for l in range(n_nonloc):
    r_l, n_p = float(body[row][0]), int(body[row][1])
    h = [[0.0] * n_p for _ in range(n_p)]
    first = [float(x) for x in body[row][2:]]
    rows = [first] + [[float(x) for x in body[row + i]] for i in range(1, n_p)]
    for i in range(n_p):
        for j in range(i, n_p):
            h[i][j] = rows[i][j - i]
    row += n_p
    k = None
    if l > 0:
        rows = [[float(x) for x in body[row + i]] for i in range(n_p)]
        k = [[0.0] * n_p for _ in range(n_p)]
        for i in range(n_p):
            for j in range(i, n_p):
                k[i][j] = rows[i][j - i]
        row += n_p
    channels.append((r_l, n_p, h, k))

lmax = n_nonloc - 1
out = [f"Pseudopotential {element} {name} from CP2K GTH_SOC_POTENTIALS",
       f"{int(z_atom):5d}{z_ion:4d}  071207 zatom,zion,pspdat",
       f"10 11 {lmax:2d} {lmax:d} 2001 0  pspcod,pspxc,lmax,lloc,mmax,r2well",
       f"  {r_loc:.8f} {n_c:4d} " + " ".join(f"{c:.8f}" for c in c_loc) + "  rloc nloc c",
       f"{n_nonloc:4d}   nnonloc"]
for l, (r_l, n_p, h, k) in enumerate(channels):
    for i in range(n_p):
        prefix = f"  {r_l:.8f} {n_p:4d} " if i == 0 else " " * 16
        out.append(prefix + " ".join(f"{h[i][j]:.8f}" for j in range(i, n_p)))
    if k is not None:
        for i in range(n_p):
            out.append(" " * 16 + " ".join(f"{k[i][j]:.8f}" for j in range(i, n_p)))
open(out_name, "w").write("\n".join(out) + "\n")
