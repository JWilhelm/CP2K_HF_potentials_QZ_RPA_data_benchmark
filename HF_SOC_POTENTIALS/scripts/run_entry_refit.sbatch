#!/bin/bash
# soc_fit.py (splittings, barycentre shifts, E_SO changes), soc_transfer.py and soc_energy_check.py for one entry <El>[-q<n>].
#SBATCH -N 1 -n 1 -c 16 -t 08:00:00 --no-requeue
#SBATCH -o logs/%x_%j.out
module load lang/Python/3.12.3-GCCcore-13.3.0 2>/dev/null || module load Python/3.12.3-GCCcore-13.3.0
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
cd "$SLURM_SUBMIT_DIR"  # folder with the scripts, HF_POTENTIALS, GTH_SOC_POTENTIALS and juerghutter_GTH
e=$1
if [ ! -f soc_fit/$e/result.json ] || ! grep -q spin_orbit_energy_change_meV soc_fit/$e/result.json; then
  python3 -u soc_fit.py $e > logs/fit_$e.log 2>&1 || { echo "$e fit FAILED"; exit 1; }
fi
echo "$e fit done"
python3 -u soc_transfer.py $e > soc_fit/$e/transfer.log 2>&1 || { echo "$e transfer FAILED"; exit 1; }
echo "$e transfer done"
python3 -u soc_energy_check.py $e > logs/check_$e.log 2>&1 || { echo "$e check FAILED"; exit 1; }
echo "$e check done"
