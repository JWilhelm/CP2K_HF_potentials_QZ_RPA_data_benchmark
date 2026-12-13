"""CP2K GTH entries (with or without SOC k_ij) -> PySCF GTH list (pbc.gto.pseudo.parse format) and {l: full k matrix}."""
import numpy as np
from gth_entries import read_entries, parse


def full_symmetric(upper_rows, n):
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            m[i, j] = m[j, i] = upper_rows[i][j - i]
    return m


def pyscf_potential(path, element, name):
    """(PySCF GTH list, {l: k matrix} (empty without SOC))."""
    a = parse(read_entries(path)[(element, name)])
    n_elec = [int(x) for x in a["n_elec"]]
    local = [float(x) for x in a["local"]]
    r_loc, n_c, c = local[0], int(local[1]), local[2:]
    out = [n_elec, r_loc, n_c, c, a["nprj"]]
    ks = {}
    for l, (r, n, h, k) in enumerate(a["nl"]):
        out.append((r, n, full_symmetric(h, n).tolist() if n else []))
        if k:
            ks[l] = full_symmetric(k, n)
    return out, ks
