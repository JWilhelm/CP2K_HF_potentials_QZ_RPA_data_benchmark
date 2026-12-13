#!/usr/bin/env python3
"""Summary of the UZH check: per element and potential the largest |dE|/target of the occupied states at hf_ref (and the
state), the largest U1 ratio, and the largest |dE| (meV) of the occupied states in pbe_ref, cation and promote.
Usage: collect_uzh.py [top ...] (default uzh uzh_pub; uzh_trial = trial refits)."""
import os, sys
from uzh_check import VALENCE, potential_name


def summary(path):
    out, failed = {}, []
    for line in open(path):
        if line.startswith("#"):
            continue
        w = line.split()
        if w[1] == "FAILED":
            failed.append(w[0]); continue
        s, kind, de, ratio, occ = w[0], w[6], float(w[7]), float(w[8]), float(w[4])
        d = out.setdefault(s, {"occ_ratio": 0.0, "u1_ratio": 0.0, "occ_mev": 0.0, "worst": ""})
        if kind in ("SC", "VA") and occ > 0:
            if ratio > d["occ_ratio"]:
                d["occ_ratio"], d["worst"] = ratio, f"l{w[2]}n{w[3]}{kind}"
            d["occ_mev"] = max(d["occ_mev"], abs(de))
        if kind == "U1":
            d["u1_ratio"] = max(d["u1_ratio"], ratio)
    return out, failed


if __name__ == "__main__":
    tops = sys.argv[1:] or ["uzh", "uzh_pub"]
    nan = float("nan")
    print(f"{'set':9s} {'el':3s} {'potential':20s} | hf_ref occ/tgt worst        U1/tgt | max |dE| occupied (meV): "
          f"hf_ref  pbe_ref  cation  promote")
    for top in tops:
        for el in VALENCE:
            p = f"{top}/{el}/errors.txt"
            if not os.path.exists(p):
                continue
            s, failed = summary(p)
            g = lambda k, f: s[k][f] if k in s else nan
            print(f"{top:9s} {el:3s} {potential_name(el, top == 'uzh_pub'):20s} | {g('hf_ref','occ_ratio'):7.2f} "
                  f"{s.get('hf_ref', {}).get('worst', ''):12s} {g('hf_ref','u1_ratio'):8.2f} | {g('hf_ref','occ_mev'):24.2f} "
                  f"{g('pbe_ref','occ_mev'):8.2f} {g('cation','occ_mev'):7.2f} {g('promote','occ_mev'):8.2f}"
                  + (f"  FAILED {','.join(failed)}" if failed else ""))
