#!/usr/bin/env python3
"""One line per converged run: FINAL if every kind's basis and potential equal (number by number) an entry of the final data files
(potential: HF_SOC_POTENTIALS for runs with &SOC, HF_POTENTIALS otherwise; POTENTIAL ALL = all-electron, always final)."""
import json, os

def old_entries(x):
    bad = []
    for k in x["kinds"]:
        if not k["basis_final"]:
            bad.append("%s:B(%s)" % (k["element"], k["basis"]))
        if k["potential"] != "ALL" and not (k["potential_final"] if x["soc"] else k["potential_final_scalar"]):
            bad.append("%s:P(%s%s)" % (k["element"], k["potential"], " inline" if k["inline_potential"] else ""))
    return bad

if __name__ == "__main__":
    for x in sorted((x for x in json.load(open("runs.json")) if "error" not in x), key=lambda x: x["out"]):
        bad = old_entries(x)
        print(("SOC " if x["soc"] else "    ") + os.path.dirname(x["out"]).split("/")[-1][:14].ljust(14), x["project"].strip('"').ljust(26),
              "FINAL" if not bad else "old: " + " ".join(bad))
