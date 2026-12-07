#!/bin/bash
# One karst simulation = one task of a job array. Submitted by run_al.py --executor slurm, never by hand:
#   sbatch --array=0-N --output=<workdir>/slurm_logs/karst_%A_%a.out slurm/karst_sim.sbatch <run-dir list>
# Line (task id + 1) of the list is the run dir; its run.sh runs karst and leaves DONE / FAILED.
#
# Resources as in the original runs (simulation_scripts/batchRun_karst). Extra options (partition,
# account) go in run_al.py --sim-sbatch-args, e.g. "-p msismall,pkkang".
#SBATCH --job-name=karst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=15G
#SBATCH --time=96:00:00

# Runtime libraries: install_pnm_msi.sh links BLAS/LAPACK/METIS/SCOTCH/MUMPS statically; if karst was built
# with a gcc module, load the same one here so libgfortran / libstdc++ are found, e.g.
# module load gcc/13.1.0

LIST=${1:?usage: karst_sim.sbatch <run-dir list>}
TASK=${SLURM_ARRAY_TASK_ID:?not an array task}
RUN_DIR=$(sed -n "$((TASK + 1))p" "$LIST")
if [ -z "$RUN_DIR" ] || [ ! -f "$RUN_DIR/run.sh" ]; then
    echo "no run dir for array task $TASK in $LIST" >&2
    exit 1
fi
echo "array task $TASK: $RUN_DIR (job ${SLURM_ARRAY_JOB_ID:-?}, node $(hostname))"
exec bash "$RUN_DIR/run.sh"
