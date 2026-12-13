#!/usr/bin/env python3
"""0255: RPA+SOC twins with the final HF_SOC_POTENTIALS (cp2k_data_updates c0d87af, md5 52f93a2d: k_ij refit 4ef7f1b of the SOC session)
for every run of lattice_constants.csv that had an SOC twin with the earlier k_ij (0245 socfit_<crystal>, 0247 soc_<run>).
Input = final .restart of the no-SOC run plus &SOC, POTENTIAL_FILE_NAME HF_SOC_POTENTIALS_c0d87af and for every kind the name of the
HF_POTENTIALS entry identical to the one the run read (HF_SOC_POTENTIALS has the same names). Start cell, atoms and BFGS Hessian: the last ones of
the earlier SOC twin if there is one (converged or stopped after at least one step), else those of the no-SOC run.
Usage, in 0255_qz_rpa_lattice_benchmark/runs: python mk_soc_final.py <ROOT> <FINAL dir> <no-SOC run> [<converged SOC twin>] ...
(runs as paths relative to ROOT without .inp; a twin argument "-" means none). Writes soc_final_<project>.inp and _start.Hessian."""
import os, re, shutil, sys
from hessian_v2_to_v1 import hessian_v2_to_v1
from scan_runs import entry, file_entries, final_names, parse_input

ROOT, FINAL = sys.argv[1], sys.argv[2]
SOC_FILE = "HF_SOC_POTENTIALS_c0d87af"
shutil.copy(os.path.join(FINAL, "HF_SOC_POTENTIALS"), SOC_FILE)
soc_entries = file_entries(SOC_FILE)


def section(text, name):
    m = re.search(r"\n( *)&%s\n.*?\n\1&END %s\n" % (name, name), text, re.S)
    assert m, name
    return m.group(0)


args = sys.argv[3:]
for run, twin in zip(args[::2], args[1::2]):
    src = os.path.join(ROOT, run)
    info = parse_input(src + ".inp")
    new = "soc_final_" + info["project"]
    t = open(os.path.join(os.path.dirname(src), info["project"] + "-1.restart")).read()
    n_proj = len(re.findall(r'PROJECT_NAME "?%s"?\n' % info["project"], t))
    t = re.sub(r'PROJECT_NAME "?%s"?\n' % info["project"], 'PROJECT_NAME "%s"\n' % new, t)
    t = re.sub(r"\n *STEP_START_VAL \d+", "", t)
    t = re.sub(r"\n *&POTENTIAL\n.*?&END POTENTIAL", "", t, flags=re.S)
    t = re.sub(r"(BASIS_SET_FILE_NAME +)(\S+)",
               lambda m: m.group(1) + (m.group(2) if m.group(2).startswith("/") else os.path.join(os.path.dirname(src), m.group(2))), t)
    t = re.sub(r"\n *POTENTIAL_FILE_NAME (?!ALL_POTENTIALS)\S+", "", t)
    t, n_file = re.subn(r"(\n( *)BASIS_SET_FILE_NAME \S+)(?!(?:.*\n)*? *BASIS_SET_FILE_NAME)", r"\1\n\2POTENTIAL_FILE_NAME %s" % SOC_FILE, t,
                        count=1)
    for k in info["kinds"]:
        if k["potential"] == "ALL":
            continue
        values = k["inline_potential"] or entry(k["element"], k["potential"], info["potential_files"])[1]
        names = [n for n in final_names(k["element"], values, os.path.join(FINAL, "HF_POTENTIALS")) if re.fullmatch(r"GTH-HF-q\d+", n)]
        assert len(names) == 1 and (k["element"], names[0]) in soc_entries, (run, k, names)
        pattern = r'(&KIND +"?%s"?\n(?:(?!&END KIND).)*?POTENTIAL +)"?[\w.-]+"?' % k["label"]
        if not re.search(pattern, t, re.S):  # kind whose potential was an inline &POTENTIAL: name line removed with the block
            pattern = r'(&KIND +"?%s"?\n(?:(?!&END KIND).)*?BASIS_SET +[^\n]+\n( *))' % k["label"]
            t, n = re.subn(pattern, r'\1POTENTIAL "%s"\n\2' % names[0], t, count=1, flags=re.S)
        else:
            t, n = re.subn(pattern, r'\1"%s"' % names[0], t, count=1, flags=re.S)
        assert n == 1, (run, k["label"])
    t, n_soc = re.subn(r"(\n *&DFT\n)", r"\1     &SOC\n     &END SOC\n", t, count=1)
    start = os.path.join(ROOT, twin) if twin != "-" else src
    start_project = parse_input(start + ".inp")["project"] if twin != "-" else info["project"]
    if twin != "-":
        tw = open(os.path.join(os.path.dirname(start), start_project + "-1.restart")).read()
        for name in ("CELL", "COORD"):
            t = t.replace(section(t, name), section(tw, name))
    t = re.sub(r"\n *&BFGS\n *USE_MODEL_HESSIAN T\n *&END BFGS", "", t)
    if "&BFGS" not in t:
        t = t.replace("   &END CELL_OPT", "     &BFGS\n       RESTART_HESSIAN T\n       RESTART_FILE_NAME x\n     &END BFGS\n   &END CELL_OPT", 1)
    t, n_hess = re.subn(r"RESTART_FILE_NAME \S+", "RESTART_FILE_NAME %s_start.Hessian" % new, t)
    assert (n_proj, n_file, n_soc, n_hess) == (1, 1, 1, 1) and t.count("&BFGS") == 1 and "&POTENTIAL" not in t and "-SOC" not in t, run
    open(new + ".inp", "w").write(t)
    shutil.copy(os.path.join(os.path.dirname(start), start_project + "-BFGS.Hessian"), new + "_start.Hessian")
    hessian_v2_to_v1(new + "_start.Hessian")
    print(new, "start", "earlier SOC twin " + twin if twin != "-" else "no-SOC run",
          re.findall(r'POTENTIAL +"([^"]+)"', t), re.findall(r"\w+_FILE_NAME \S+", t))
