#!/usr/bin/env python3
"""0255: RPA cell optimisations of the 0142 crystals that have no converged run with the final data files (cp2k_data_updates 1b3aa3f:
BASIS_QZ_RPA md5 3d38f6b6, HF_POTENTIALS md5 a4609026): InSe (In GTH-HF-q21), KTaO3 (Ta GTH-HF-q13), brucite (H QZ-RPA-AE instead of
the diffuse test basis QZ-RPA-AE-DIFF), diamond (r3co_C stopped after evaluation 4 at -223 bar) and ScF3 (r3co_ScF3, time limit in
evaluation 4 at +340 bar); diamond and ScF3 continue from their last restart. PbS, PbI2 with Pb QZ-RPA-DEC (f5e3abd) from the converged
standard run.
Start = final cell + atoms (.restart) and BFGS Hessian (version 1) of the 0142 run, same numerics; inline &POTENTIAL copies removed,
potential names GTH-HF-REV-q<n>[-rev2] -> GTH-HF-q<n> of HF_POTENTIALS. Run in <dyncrys>/0255_qz_rpa_lattice_benchmark/runs."""
import re, shutil, sys
from hessian_v2_to_v1 import hessian_v2_to_v1

R = "/scratch/hpc-prf-metdyn/eprop2d1_Jan/54_Claude/gw_p43_rpa_rirs_small_cell_full_kp/0142_rpa_benchmark_round1/rpa/"
SOURCES = {"InSe": R + "b10co_otus/o18co_InSe", "KTaO3": R + "b10co_otus/p17co_KTaO3",
           "MgOH2_brucite": R + "b10co_otus/o18co_MgOH2_brucite", "C": R + "b10co/r3co_C",
           "ScF3": R + "b10co/r3co_ScF3",
           # Pb QZ-RPA-DEC (less contracted standard Pb set, cp2k_data_updates f5e3abd) from the converged standard runs
           "PbS_PbDEC": (R + "b10co/p17co_PbS", {"Pb": "QZ-RPA-DEC"}),
           "PbI2_PbDEC": (R + "../../0242_rerun_new_gth_hf/h242_PbI2", {"Pb": "QZ-RPA-DEC"})}

for crystal, src in SOURCES.items():
    if len(sys.argv) > 1 and crystal not in sys.argv[1:]:
        continue
    src, basis_change = src if isinstance(src, tuple) else (src, {})
    old, new = src.split("/")[-1], "f255_" + crystal
    t = open(src + "-1.restart").read()
    t, n = re.subn(r'PROJECT_NAME "?%s"?' % old, 'PROJECT_NAME "%s"' % new, t)
    assert n == 1, crystal
    t = re.sub(r"\n *STEP_START_VAL \d+", "", t)
    t = re.sub(r"\n *BASIS_SET_FILE_NAME \S+", "", t)
    t = re.sub(r"\n *POTENTIAL_FILE_NAME (?!ALL_POTENTIALS)\S+", "", t)
    t, n = re.subn(r"(\n *)(&QS\b|&MGRID\b)", r"\1BASIS_SET_FILE_NAME BASIS_QZ_RPA\1POTENTIAL_FILE_NAME HF_POTENTIALS\1\2", t, count=1)
    assert n == 1, crystal
    t = re.sub(r"\n *&POTENTIAL\n.*?&END POTENTIAL", "", t, flags=re.S)
    t = re.sub(r'POTENTIAL "GTH-HF-REV-(q\d+)(-rev2)?"', r'POTENTIAL "GTH-HF-\1"', t)
    t = t.replace('"QZ-RPA-AE-DIFF"', '"QZ-RPA-AE"')
    for el, basis in basis_change.items():
        t, n = re.subn(r'(&KIND "?%s"?\n\s*BASIS_SET )"[^"]+"' % el, r'\1"%s"' % basis, t)
        assert n == 1, (crystal, el)
    t = re.sub(r"\n *&BFGS\n *USE_MODEL_HESSIAN T\n *&END BFGS", "", t)  # first runs started from the model Hessian
    if "&BFGS" not in t:  # runs started without a Hessian have no &BFGS section (BFGS is the CELL_OPT default)
        t = t.replace("   &END CELL_OPT", "     &BFGS\n       RESTART_HESSIAN T\n       RESTART_FILE_NAME x\n     &END BFGS\n   &END CELL_OPT", 1)
    t, n = re.subn(r"RESTART_FILE_NAME \S+", "RESTART_FILE_NAME %s_start.Hessian" % new, t)
    assert n == 1 and t.count("&BFGS") == 1 and "&POTENTIAL" not in t and "REV" not in t, crystal
    open(new + ".inp", "w").write(t)
    shutil.copy(src + "-BFGS.Hessian", new + "_start.Hessian")
    hessian_v2_to_v1(new + "_start.Hessian")
    print(new, re.findall(r'(BASIS_SET|POTENTIAL) +"([^"]+)"', t), re.findall(r"\w+_FILE_NAME \S+", t))
