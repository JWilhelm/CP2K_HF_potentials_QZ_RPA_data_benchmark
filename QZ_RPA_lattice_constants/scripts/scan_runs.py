#!/usr/bin/env python3
"""Scan all converged RPA cell optimisations (CP2K "GEOMETRY OPTIMIZATION COMPLETED") of 0142/0230/0238/0242/0245/0247/0248 on the cluster.
For each run: final cell from <project>-1.restart, last pressure deviation, number of evaluations, SOC on/off, and for every kind the
basis/potential entry actually read (from the files named in the input or the inline &POTENTIAL), compared number by number with the
final data files of cp2k_data_updates (final_<commit>/). Writes runs.json (one record per run)."""
import glob, hashlib, json, os, re, sys

NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([EeDd][-+]?\d+)?$")


def numbers(rows):
    return [float(x.replace("D", "E").replace("d", "e")) for r in rows for x in r if NUM.match(x)]


def file_entries(path, cache={}):
    """{(element, name): [floats]} for every entry of a CP2K basis or potential file, aliases included."""
    if path in cache:
        return cache[path]
    out, cur = {}, None
    for line in open(path, errors="replace"):
        t = line.split("#")[0].split()
        if not t:
            continue
        if re.fullmatch(r"[A-Z][a-z]?", t[0]) and len(t) >= 2 and not NUM.match(t[1]):
            cur = [(t[0], n) for n in t[1:]]
            for k in cur:
                out[k] = []
        elif cur:
            for k in cur:
                out[k].append(t)
    cache[path] = {k: numbers(v) for k, v in out.items()}
    return cache[path]


def same(x, y):
    return len(x) == len(y) and all(abs(a - b) <= 1e-8 * max(1.0, abs(a)) for a, b in zip(x, y))


def final_names(el, values, path):
    return sorted(n for (e, n), v in file_entries(path).items() if e == el and same(v, values))


def parse_input(inp):
    d = os.path.dirname(inp)
    text = open(inp, errors="replace").read()
    bfiles = [os.path.join(d, f.strip('"')) for f in re.findall(r"^\s*BASIS_SET_FILE_NAME\s+(\S+)", text, re.M | re.I)]
    pfiles = [os.path.join(d, f.strip('"')) for f in re.findall(r"^\s*POTENTIAL_FILE_NAME\s+(\S+)", text, re.M | re.I)]
    project = re.search(r"^\s*PROJECT(?:_NAME)?\s+(\S+)", text, re.M | re.I).group(1).strip('"')
    soc = bool(re.search(r"^\s*&SOC\b", text, re.M | re.I))
    kinds = []
    for m in re.finditer(r"^\s*&KIND\s+(\S+)(.*?)^\s*&END\s+KIND", text, re.M | re.I | re.S):
        label, body = m.group(1).strip('"'), m.group(2)
        el = re.search(r"^\s*ELEMENT\s+(\S+)", body, re.M | re.I)
        el = el.group(1) if el else re.match(r"[A-Z][a-z]?", label).group(0)
        bas = [l.split()[-1].strip('"') for l in body.splitlines() if re.match(r"\s*BASIS_SET\s", l, re.I)
               and not re.search(r"\bRI_|AUX", l, re.I)]
        pot = re.search(r"^\s*POTENTIAL\s+(\S+)", body, re.M | re.I)
        inline = re.search(r"^\s*&POTENTIAL\b(.*?)^\s*&END\s+POTENTIAL", body, re.M | re.I | re.S)
        kinds.append(dict(label=label, element=el, basis=bas[0] if bas else None,
                          potential=pot.group(1).strip('"') if pot else None,
                          inline_potential=numbers([l.split() for l in inline.group(1).splitlines()]) if inline else None))
    return dict(basis_files=bfiles, potential_files=pfiles, project=project, soc=soc, kinds=kinds)


def entry(el, name, files):
    for f in files:
        if os.path.exists(f) and (el, name) in file_entries(f):
            return f, file_entries(f)[(el, name)]
    return None, None


def md5(f):
    return hashlib.md5(open(f, "rb").read()).hexdigest() if f and os.path.exists(f) else None


def restart_cell(path):
    text = open(path, errors="replace").read()
    cell = re.search(r"^\s*&CELL\b(.*?)^\s*&END\s+CELL", text, re.M | re.S).group(1)
    vec = {k: list(map(float, re.search(r"^\s*%s\s+(\S+)\s+(\S+)\s+(\S+)" % k, cell, re.M).groups())) for k in "ABC"}
    return [vec["A"], vec["B"], vec["C"]]


if __name__ == "__main__":
    ROOT, FINAL = sys.argv[1], sys.argv[2]
    RUNS_DIR = os.path.abspath(os.environ["RUNS_0255"])
    DIRS = ["0142_rpa_benchmark_round1/rpa/*", "0230_rpa_soc_heavy_crystals", "0238_decontracted_hard_cases", "0242_rerun_new_gth_hf",
            "0245_rpa_soc_fitted_k", "0247_soc_twins", "0248_variant_dec",
            RUNS_DIR]  # f255 and soc_final reruns (absolute path of 0255_qz_rpa_lattice_benchmark/runs)
    rel = lambda path: ("0255_qz_rpa_lattice_benchmark/runs/" + os.path.relpath(path, RUNS_DIR) if path.startswith(RUNS_DIR + "/")
                        else os.path.relpath(path, ROOT))  # no cluster paths in the published table
    records = []
    for d in DIRS:
        for out in sorted(glob.glob(os.path.join(ROOT, d, "*.out"))):
            if not os.path.exists(out):
                records.append(dict(out=rel(out), error="broken symlink"))
                continue
            txt = open(out, errors="replace").read()
            if "GEOMETRY OPTIMIZATION COMPLETED" not in txt:
                continue
            inp = out[:-4] + ".inp"
            if not os.path.exists(inp):
                continue
            try:
                info = parse_input(inp)
            except Exception as e:  # report, never skip silently
                records.append(dict(out=rel(out), error="input parse: %s" % e))
                continue
            rst = os.path.join(os.path.dirname(out), info["project"] + "-1.restart")
            p = re.findall(r"Pressure deviation with constraint \[bar\]\s+(\S+)", txt) or \
                re.findall(r"Pressure deviation (?:without constraint )?\[bar\]\s+(\S+)", txt)
            kinds = []
            for k in info["kinds"]:
                bf, bv = entry(k["element"], k["basis"], info["basis_files"]) if k["basis"] else (None, None)
                if k["inline_potential"]:
                    pf, pv = "inline", k["inline_potential"]
                else:
                    pf, pv = entry(k["element"], k["potential"], info["potential_files"]) if k["potential"] else (None, None)
                pot_final_file = os.path.join(FINAL, "HF_SOC_POTENTIALS" if info["soc"] else "HF_POTENTIALS")
                kinds.append(dict(k, inline_potential=bool(k["inline_potential"]), basis_file=bf and rel(bf),
                                  potential_file=pf if pf in (None, "inline") else rel(pf),
                                  basis_final=final_names(k["element"], bv, os.path.join(FINAL, "BASIS_QZ_RPA")) if bv else None,
                                  potential_final=final_names(k["element"], pv, pot_final_file) if pv else None,
                                  potential_final_scalar=final_names(k["element"], pv, os.path.join(FINAL, "HF_POTENTIALS")) if pv else None))
            records.append(dict(out=rel(out), inp=rel(inp), project=info["project"], soc=info["soc"],
                                restart=rel(rst) if os.path.exists(rst) else None,
                                cell=restart_cell(rst) if os.path.exists(rst) else None,
                                pressure_bar=float(p[-1]) if p else None, evaluations=txt.count("ENERGY| Total FORCE_EVAL"),
                                basis_files={os.path.basename(f): md5(f) for f in info["basis_files"]},
                                potential_files={os.path.basename(f): md5(f) for f in info["potential_files"]}, kinds=kinds,
                                mtime=os.path.getmtime(out)))
    json.dump(records, open("runs.json", "w"), indent=1)
    print(len(records), "converged runs;", sum("error" in r for r in records), "parse errors")
