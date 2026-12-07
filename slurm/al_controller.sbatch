#!/bin/bash
# AL controller for long simulations: one short job per step, simulations as separate job arrays.
#
#   step:  label the finished simulations -> fit -> select the next points -> submit them as one
#          job array (slurm/karst_sim.sbatch) -> resubmit this script with --dependency=afterany:<array>
#   The controller holds no resources while karst runs; every step is resumable (state in the workdir).
#
#   mkdir -p slurm_logs
#   sbatch -A adeshwal slurm/al_controller.sbatch --task pd --workdir runs/replay_B --pool csv --labeler csv ... \
#          --sim-sbatch-args "-p msismall"
#
# All arguments go to `run_al.py run --executor slurm`. Exit codes of run_al.py:
#   0 finished, 4 simulations submitted / still running (resubmit after the array), 3 walltime checkpoint.
#SBATCH --job-name=pnm_al_ctl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x_%j.out
##SBATCH --partition=msismall

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}" || exit 1
mkdir -p slurm_logs

if [ -z "${PYTHON:-}" ]; then
    ENV_DIR=${PNM_AL_ENV:-$PWD/env}
    if [ ! -x "$ENV_DIR/bin/python" ]; then
        echo "ERROR: no Python env at $ENV_DIR - run 'bash setup_msi.sh' on a login node first"
        exit 1
    fi
    # shellcheck disable=SC1091
    source "$ENV_DIR/bin/activate"
    PYTHON="$ENV_DIR/bin/python"
fi
export HF_HUB_OFFLINE=1          # compute nodes: TabICL reads the checkpoint prefetched by setup_msi.sh
# Keep the account this job was submitted with (sbatch -A ...) for the resubmitted controller and the
# simulation arrays: sbatch reads SBATCH_ACCOUNT like -A, and every sbatch below inherits it.
if [ -z "${SBATCH_ACCOUNT:-}" ] && [ -n "${SLURM_JOB_ACCOUNT:-}" ]; then
    export SBATCH_ACCOUNT=$SLURM_JOB_ACCOUNT
fi
SBATCH=${SBATCH:-sbatch}
SCRIPT=${PNM_AL_CTL_SCRIPT:-slurm/al_controller.sbatch}
STEPS=${PNM_AL_STEPS:-0}
MAX_STEPS=${PNM_AL_MAX_STEPS:-500}

WORKDIR=""
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
    case "${ARGS[i]}" in
        --workdir) WORKDIR=${ARGS[i + 1]:-} ;;
        --workdir=*) WORKDIR=${ARGS[i]#--workdir=} ;;
    esac
done
if [ -z "$WORKDIR" ]; then
    echo "ERROR: pass --workdir"
    exit 1
fi

resubmit() {   # resubmit [sbatch options...]
    if [ "$STEPS" -ge "$MAX_STEPS" ]; then
        echo "not resubmitting: already $STEPS steps (PNM_AL_MAX_STEPS)"; return 1
    fi
    PNM_AL_STEPS=$((STEPS + 1)) "$SBATCH" --export=ALL "$@" "$SCRIPT" "${ARGS[@]}"
}

"$PYTHON" run_al.py run --executor slurm "${ARGS[@]}"
RC=$?

case "$RC" in
    0) echo "experiment finished"; exit 0 ;;
    4) JOB=$(tr -d '[:space:]' < "$WORKDIR/sim_job_id")
       echo "waiting for simulation job $JOB"
       resubmit "--dependency=afterany:$JOB" || exit 1
       exit 0 ;;
    3) echo "walltime checkpoint"; resubmit || exit 1; exit 0 ;;
    *) echo "run_al.py failed with exit code $RC (fix it, then sbatch this script again: it resumes)"; exit "$RC" ;;
esac
