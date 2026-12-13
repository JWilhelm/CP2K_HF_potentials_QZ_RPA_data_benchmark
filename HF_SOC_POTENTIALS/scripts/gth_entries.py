"""Read GTH entries (with or without SOC k_ij) from CP2K potential files (0230 version + all header aliases)."""
def read_entries(fname):
    out, cur, name = {}, None, None
    for line in open(fname):
        s = line.split("#")[0].rstrip()
        if not s.strip():
            continue
        if s[0].isalpha():
            words = s.split()
            lines = []
            for alias in words[1:]:  # every name of the header line ('Pb GTH-PADE-q4 GTH-LDA-q4 ...')
                out[(words[0], alias)] = lines
            name = True; continue
        if name: lines.append(s)
    return out

def parse(lines):
    """Return dict: n_elec, local (r, coeffs), nonlocal list of (r, n, h rows, k rows or None), soc flag."""
    toks = [l.split() for l in lines]
    n_elec = toks[0]; r_loc = toks[1]
    w = toks[2]; nprj = int(w[0]); soc = len(w) > 1 and w[1].upper() == "SOC"
    i = 3; nl = []
    for l in range(nprj):
        r = float(toks[i][0]); n = int(toks[i][1]); h = [list(map(float, toks[i][2:]))]; i += 1
        for j in range(1, n): h.append(list(map(float, toks[i]))); i += 1
        k = None
        if soc and l > 0:
            k = []
            for j in range(n): k.append(list(map(float, toks[i]))); i += 1
        nl.append((r, n, h, k))
    return dict(n_elec=n_elec, local=r_loc, nprj=nprj, soc=soc, nl=nl)
