#!/bin/bash
# soc_molecule.py for the molecules given as arguments, one after the other with 16 threads (refit_energy).
#SBATCH -N 1 -n 1 -c 16 -t 12:00:00 --no-requeue
#SBATCH -o logs/%x_%j.out
module load lang/Python/3.12.3-GCCcore-13.3.0 2>/dev/null || module load Python/3.12.3-GCCcore-13.3.0
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
cd "$SLURM_SUBMIT_DIR"  # folder with the scripts, HF_POTENTIALS, GTH_SOC_POTENTIALS and juerghutter_GTH
for m in "$@"; do python3 -u soc_molecule.py $m > soc_molecule/$m.log 2>&1; echo "$m exit $?"; done
