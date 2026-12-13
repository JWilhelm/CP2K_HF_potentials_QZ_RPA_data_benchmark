#!/bin/bash
# Copy .inp, final -1.restart, last 200 lines of .out and the progress lines of every run in chosen_runs.txt from the cluster into
# <benchmark>/runs/<run>/ (files go through ssh as base64: no scp to the cluster needed).
# Usage: RUN_ROOT=<folder with the 0142.. runs> RUNS_0255=<0255_qz_rpa_lattice_benchmark/runs folder> CLUSTER=<command that opens a shell on the cluster, e.g. "ssh host"> bash collect_runs.sh <benchmark folder>
B=$1
R=${RUN_ROOT:?}
W=${RUNS_0255:?}
tr ' ' '\n' < chosen_runs.txt | grep -v '^-$' | sort -u > files_list.txt
{ echo "cat > $W/files_list.txt <<'L'"; cat files_list.txt; echo L; cat <<EOS
cd $W; rm -rf collect; mkdir collect
while read p; do n=\$(basename \$p); d=collect/\$n; mkdir -p \$d
  case \$p in 0255_qz_rpa_lattice_benchmark/runs/*) src=$W/\$n ;; *) src=$R/\$p ;; esac
  cp \$src.inp \$d/
  proj=\$(grep -m1 -E "^ *PROJECT(_NAME)? " \$src.inp | awk '{print \$2}' | tr -d '"')
  cp \$(dirname \$src)/\$proj-1.restart \$d/
  tail -n 200 \$src.out > \$d/\$n.out_tail
  grep -E "OPT\| Pressure deviation|ENERGY\| Total FORCE_EVAL|CELL\| Vector|GEOMETRY OPTIMIZATION COMPLETED" \$src.out > \$d/\$n.progress
  # published copies: no cluster paths, user or node names
  sed -i -e "s|$W|0255_qz_rpa_lattice_benchmark/runs|g" -e "s|$R/||g" \$d/*
done < files_list.txt
echo BEGIN; tar czf - -C collect . | base64; echo END
EOS
} | ${CLUSTER:?} bash -s 2>/dev/null \
  | sed -n '/^BEGIN$/,/^END$/p' | sed '1d;$d' | base64 -d > collect.tgz
rm -rf $B/runs; mkdir -p $B/runs; tar xzf collect.tgz -C $B/runs; rm collect.tgz
# published copies: no user, node or cluster folder names (CP2K wraps the folder of PROGRAM STOPPED IN over up to 4 lines)
perl -pi -e 's/(PROGRAM RAN (ON|BY)|Program compiled on)( +)\S+$/$1$3-/' $B/runs/*/*
perl -0pi -e 's/(PROGRAM STOPPED IN +)\S+\n(?: {40,}\S+\n)*/$1-\n/g' $B/runs/*/*.out_tail
for d in $B/runs/*; do [ $(ls $d | wc -l) -eq 4 ] || echo "INCOMPLETE $d"; done
echo "$(ls $B/runs | wc -l) runs collected"
