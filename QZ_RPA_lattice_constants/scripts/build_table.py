#!/usr/bin/env python3
"""RPA lattice constants with the final data files (cp2k_data_updates): one row per crystal and lattice parameter.
Input: runs.json from scan_runs.py (all converged CELL_OPTs, entries compared number by number with the final files).
Standard rows: every kind uses the final QZ-RPA basis and the GTH-HF potential (alias GTH-HF) or the all-electron entry.
Variant rows: final entries that are not the standard choice (Pb GTH-HF-q14 + QZ-RPA-q14, QZ-RPA-DEC-q<n>, other q).
SOC column: the converged SOC twin of the same no-SOC run (0255 soc_final_<run>, 0247 soc_<run>, or 0245 socfit_<crystal>), if its
SOC potentials equal HF_SOC_POTENTIALS. Experiment and experiment without zero-point/thermal expansion: 0166 JSON + EXTRA below.
Writes lattice_constants.csv, open_crystals.txt and prints the MAE."""
import csv, json, math, sys
from summarize_entries import old_entries

J = sys.argv[1]  # 0166 lattice_parameters_and_mean_absolute_errors.json
# crystals of the 0142 set absent from the 0166 JSON: (experiment, experiment without zero point / thermal or None, source)
EXTRA = {("c_BN", "a"): ("3.607", "3.601", "exp Zhang 2018; static Klimes 2015"),
         ("BP", "a"): (None, "4.523", "static Klimes 2015"),
         ("AlSb", "a"): ("6.128", "6.1177", "exp Zhang 2018; QHA PBE-D3 0157 (12 Dec 2026)"),
         ("Mg2Si", "a"): ("6.3499", "6.3178", "exp Kasai 2017 (295 K); QHA PBE-D3 0157"),
         ("MgO", "a"): ("4.2117", "4.1899", "exp Zhang 2018; QHA r2SCAN+rVV10 0157 (7 Dec 2026)"),
         ("alpha_quartz", "a"): ("4.9137", None, "COD 9005017, 298 K, no correction"),
         ("alpha_quartz", "c"): ("5.4047", None, "COD 9005017, 298 K, no correction"),
         ("CO2", "a"): ("5.5544", None, "near 6 K, no correction"),
         ("ScF3", "a"): ("4.026", None, "Greve 2010, 10 K, no correction (added to the set 30 Nov 2026)")}
# why a crystal of the set has no converged run with final standard entries (state 13 Dec 2026)
OPEN_REASON = {
    "InSe": "rerun f255_InSe with final In GTH-HF-q21 queued (old run: In rev2 refit)",
    "KTaO3": "rerun f255_KTaO3 with final Ta GTH-HF-q13 queued (old run: Ta rev2 refit)",
    "MgOH2_brucite": "rerun f255_MgOH2_brucite with final H QZ-RPA-AE queued (old run: diffuse test basis QZ-RPA-AE-DIFF)",
    "C": "continuation f255_C of r3co_C queued (old run stopped after evaluation 4 at -223 bar)",
    "ScF3": "continuation f255_ScF3 of r3co_ScF3 queued (old run hit the time limit in evaluation 4 at +340 bar)",
    "MoO3": "not converged, left out by Jan (~8.5 h per evaluation)",
    "PdO": "not run", "YN": "not run",
    "ScN": "not run: PBE-D3 gap -0.015 eV on 9x9x9, AUTO_RI needs a positive gap"}
STANDARD_PRIORITY = ("h242_", "g242_", "g242b_", "o18co_", "p24co_", "p17co_", "co17_", "co16_", "h06_", "cj_", "s4n_", "r3co_")
VARIANT_PREFIX = ("q14_", "d14_", "v248_", "w248_", "dPb_", "f255_")
SUFFIX = ("_v4", "_k8", "_s1", "_PbDEC")


def crystal_of(project):
    c = project.split("_", 1)[1]
    for s in SUFFIX:
        c = c.replace(s, "")
    return {"PbO": "PbO_litharge"}.get(c, c)


def conventional(crystal, cell):
    A, B, C = cell
    n = lambda v: math.sqrt(sum(x * x for x in v))
    ang = lambda u, v: math.degrees(math.acos(sum(x * y for x, y in zip(u, v)) / (n(u) * n(v))))
    a, b, c = n(A), n(B), n(C)
    al, be, ga = ang(B, C), ang(A, C), ang(A, B)
    add = lambda u, v, f=1: [x + f * y for x, y in zip(u, v)]
    if crystal == "ice_xi":  # base-centred orthorhombic, A = a_o, A + 2B = b_o
        return {"a": a, "b": n(add(A, B, 2)), "c": c}
    if all(abs(x - 60) < 1e-3 for x in (al, be, ga)):
        return {"a": a * math.sqrt(2)}  # fcc primitive
    if all(abs(x - 90) < 1e-3 for x in (al, be, ga)):
        if abs(a - b) < 1e-5 and abs(a - c) < 1e-5:
            return {"a": a}
        return {"a": a, "c": c} if abs(a - b) < 1e-5 else {"a": a, "b": b, "c": c}
    if abs(al - 90) < 1e-3 and abs(be - 90) < 1e-3 and (abs(ga - 120) < 1e-3 or abs(ga - 60) < 1e-3):
        return {"a": a, "c": c}  # hexagonal
    if abs(al - be) < 1e-3 and abs(al - ga) < 1e-3:  # rhombohedral primitive: hexagonal a, c
        return {"a": 2 * a * math.sin(math.radians(al) / 2), "c": a * math.sqrt(3 * (1 + 2 * math.cos(math.radians(al))))}
    if abs(al - 90) < 1e-3 and abs(be - 90) < 1e-3 and abs(a - b) < 1e-5:  # base-centred orthorhombic (black P)
        return {"a": n(add(A, B)), "b": n(add(B, A, -1)), "c": c}
    raise ValueError("lattice of %s not recognised: %s" % (crystal, (a, b, c, al, be, ga)))


def is_standard(x):
    for k in x["kinds"]:
        if k["potential"] == "ALL":
            continue
        if "QZ-RPA" not in k["basis_final"] or "GTH-HF" not in k["potential_final_scalar"]:
            return False
    return True


ref = {}
for e in json.load(open(J))["entries"]:
    ref[(e["crystal"], e["label"])] = (e["experiment"], e["experiment_static"], e.get("correction_source", ""))
ref.update(EXTRA)
set_crystals = sorted({c for c, _ in ref})

runs = [x for x in json.load(open("runs.json")) if "error" not in x and x["cell"]]
for x in runs:
    x["project"] = x["project"].strip('"')
final = [x for x in runs if not old_entries(x)]
nosoc = {x["project"]: x for x in final if not x["soc"]}
soc = {x["project"]: x for x in final if x["soc"]}

chosen = {}  # (crystal, variant) -> run
for p, x in nosoc.items():
    pre = next((s for s in STANDARD_PRIORITY + VARIANT_PREFIX if p.startswith(s)), None)
    if pre is None:
        continue
    crystal = crystal_of(p)
    if crystal not in set_crystals:  # test runs such as r3co_LiCl_libe010
        continue
    if is_standard(x):
        key = (crystal, "standard")
    else:
        key = (crystal, " ".join("%s:%s/%s" % (k["element"], k["basis_final"][0], k["potential_final_scalar"][0])
                                 for k in x["kinds"] if k["potential"] != "ALL" and not
                                 ("QZ-RPA" in k["basis_final"] and "GTH-HF" in k["potential_final_scalar"])))
    rank = (STANDARD_PRIORITY + VARIANT_PREFIX).index(pre)
    if key not in chosen or rank < chosen[key][0]:
        chosen[key] = (rank, x)


def soc_twin(crystal, project):
    if "soc_final_" + project in soc:  # twin with the final HF_SOC_POTENTIALS (0255 mk_soc_final.py)
        return soc["soc_final_" + project]
    if "soc_" + project in soc:
        return soc["soc_" + project]
    main_set_run = not project.startswith(("h242_",) + VARIANT_PREFIX)  # 0245 socfit_ twins start from the 0142 run
    return soc.get("socfit_" + crystal) if main_set_run else None


rows, mae = [], {"no SOC": [], "SOC": []}
for (crystal, variant), (_, x) in sorted(chosen.items()):
    params = conventional(crystal, x["cell"])
    t = soc_twin(crystal, x["project"])
    tparams = conventional(crystal, t["cell"]) if t else {}
    for label, v in params.items():
        exp, static, source = ref.get((crystal, label), (None, None, "not in the reference list"))
        cmp = float(static) if static not in (None, "-") else (float(exp) if exp not in (None, "-") else None)
        dev = 100 * (v / cmp - 1) if cmp else None
        vs = tparams.get(label)
        devs = 100 * (vs / cmp - 1) if cmp and vs else None
        if variant == "standard" and static not in (None, "-"):
            mae["no SOC"].append(abs(dev))
            if devs is not None:
                mae["SOC"].append((abs(dev), abs(devs)))
        rows.append(dict(crystal=crystal, variant=variant, parameter=label, rpa_no_soc=f"{v:.4f}",
                         rpa_soc=f"{vs:.4f}" if vs else "", experiment=exp or "", experiment_static=static or "",
                         deviation_no_soc_percent=f"{dev:+.2f}" if dev is not None else "",
                         deviation_soc_percent=f"{devs:+.2f}" if devs is not None else "",
                         compared_with="static" if static not in (None, "-") else ("experiment" if cmp else ""),
                         run_no_soc=x["inp"], pressure_no_soc_bar=f"{x['pressure_bar']:.1f}", evaluations_no_soc=x["evaluations"],
                         run_soc=t["inp"] if t else "", pressure_soc_bar=f"{t['pressure_bar']:.1f}" if t else "",
                         entries=" ".join("%s:%s/%s" % (k["element"], k["basis_final"][0] if k["basis_final"] else "-",
                                                         "ALL" if k["potential"] == "ALL" else k["potential_final_scalar"][0])
                                          for k in x["kinds"]),
                         data_files_no_soc=" ".join("%s:%s" % (f, m[:8] if m else "CP2K_DATA_DIR")
                                                     for f, m in {**x["basis_files"], **x["potential_files"]}.items()),
                         reference_source=source))
with open("chosen_runs.txt", "w") as f:
    for (crystal, variant), (_, x) in sorted(chosen.items()):
        t = soc_twin(crystal, x["project"])
        f.write("%s %s\n" % (x["inp"][:-4], t["inp"][:-4] if t else "-"))
cols = list(rows[0])
with open("lattice_constants.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols)
    w.writeheader()
    w.writerows(rows)

done = {c for (c, v) in chosen if v == "standard"}
with open("open_crystals.txt", "w") as f:
    for c in set_crystals:
        if c not in done:
            f.write("%-14s %s\n" % (c, OPEN_REASON.get(c, "no converged run with final standard entries")))
n_std = len(done & set(set_crystals))
print("crystals in the set:", len(set_crystals), "converged with final standard entries:", n_std)
print("MAE no SOC over %d parameters: %.2f %%" % (len(mae["no SOC"]), sum(mae["no SOC"]) / len(mae["no SOC"])))
if mae["SOC"]:
    print("MAE over the %d parameters with SOC twin: no SOC %.2f %%, SOC %.2f %%" % (
        len(mae["SOC"]), sum(a for a, _ in mae["SOC"]) / len(mae["SOC"]), sum(b for _, b in mae["SOC"]) / len(mae["SOC"])))
