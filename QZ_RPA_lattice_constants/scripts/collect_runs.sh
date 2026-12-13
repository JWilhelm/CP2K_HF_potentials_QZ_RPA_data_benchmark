#!/bin/bash
# Copy .inp, final -1.restart, last 200 lines of .out and the progress lines of every run in chosen_runs.txt from Otus into
# <benchmark>/runs/<run>/ (files go through ssh as base64: no scp/ProxyJump to Otus from here).
# Usage: bash collect_runs.sh <benchmark folder>
B=$1
R=/scratch/hpc-prf-metdyn/eprop2d1_Jan/54_Claude/gw_p43_rpa_rirs_small_cell_full_kp
W=/scratch/hpc-prf-dyncrys/eprop2d1_Jan/54_Claude/gw_p43_rpa_rirs_small_cell_full_kp/0255_qz_rpa_lattice_benchmark
tr ' ' '\n' < chosen_runs.txt | grep -v '^-$' | sort -u > files_list.txt
{ echo "cat > $W/files_list.txt <<'L'"; cat files_list.txt; echo L; cat <<EOS
cd $W; rm -rf collect; mkdir collect
while read p; do n=\$(basename \$p); d=collect/\$n; mkdir -p \$d
  case \$p in f255_*) src=$W/runs/\$p ;; *) src=$R/\$p ;; esac
  cp \$src.inp \$d/
  proj=\$(grep -m1 -E "^ *PROJECT(_NAME)? " \$src.inp | awk '{print \$2}' | tr -d '"')
  cp \$(dirname \$src)/\$proj-1.restart \$d/
  tail -n 200 \$src.out > \$d/\$n.out_tail
  grep -E "OPT\| Pressure deviation|ENERGY\| Total FORCE_EVAL|CELL\| Vector|GEOMETRY OPTIMIZATION COMPLETED" \$src.out > \$d/\$n.progress
done < files_list.txt
echo BEGIN; tar czf - -C collect . | base64; echo END
EOS
} | ssh -o BatchMode=yes eprop2d1@fe.otus.pc2.uni-paderborn.de "ssh -o BatchMode=yes otus bash -s" 2>/dev/null \
  | sed -n '/^BEGIN$/,/^END$/p' | sed '1d;$d' | base64 -d > collect.tgz
rm -rf $B/runs; mkdir -p $B/runs; tar xzf collect.tgz -C $B/runs; rm collect.tgz
for d in $B/runs/*; do [ $(ls $d | wc -l) -eq 4 ] || echo "INCOMPLETE $d"; done
echo "$(ls $B/runs | wc -l) runs collected"
