#!/bin/bash
#==========================================================================
#  tools/interactive_test.sh - every remaining check, inside one interactive session on MSI
#
#  Simulations run right here (--executor local, --workers parallel), no job submission.
#  Steps (in this order; each one is skipped when it already passed, so just run it again after a break):
#     unit    the unit tests (~2 min)
#     karst   tools/smoke_test.sh karst on this compute node (libraries + config keys, 1-2 min)
#     round1  replay with the real karst, 1 round (6 simulations), compare with the CSV-only run
#     round3  replay with the real karst, 3 rounds (18 simulations), compare  <- the goal
#
#  Before (in tmux, so a lost ssh connection does not end the session):
#     tmux new -s al
#     srun -A adeshwal -p interactive -N 1 -n 1 -c 6 --mem=64G -t 24:00:00 --pty bash
#     cd ~/projects/PNM_al_framework
#
#  Usage:
#     bash tools/interactive_test.sh             # all steps
#     bash tools/interactive_test.sh round1      # from round1 on (round1, round3)
#     bash tools/interactive_test.sh round1 only # just round1
#
#  Environment:
#     KARST_DIR       karst install folder (default: ../pnm_install/karst-3.0-fracture-redissolution_rediss-lagged-precipitation)
#     KARST_MODULES   modules to load first, e.g. "gcc/13.1.0" (if karst was built with a gcc module)
#     KARST_CMD       simulator command (default: the task's $KARST_DIR/bin/karst); a stub for dry runs
#     WORKERS         parallel simulations (default: SLURM_CPUS_PER_TASK, else 6)
#     TEST_DIR        where the workdirs go (default: runs/interactive_test; reused, so steps resume)
#     PYTHON          python of the framework env (default: ./env/bin/python)
#
#  If the session ends in the middle of a round: start a new session and run the same command again.
#  Finished simulations (DONE) are kept, unfinished ones start over.
#==========================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
FROM=${1:-unit}
ONLY=${2:-}
STEPS=(unit karst round1 round3)
case " ${STEPS[*]} all " in *" $FROM "*) ;; *) echo "usage: bash tools/interactive_test.sh [unit|karst|round1|round3] [only]"; exit 2 ;; esac
[ "$FROM" = all ] && FROM=unit

export KARST_DIR=${KARST_DIR:-$(dirname "$REPO")/pnm_install/karst-3.0-fracture-redissolution_rediss-lagged-precipitation}
PYTHON=${PYTHON:-$REPO/env/bin/python}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-6}}
TEST_DIR=${TEST_DIR:-$REPO/runs/interactive_test}
COMMON=(--task pd --pool csv --init-points 4 --init-seeds 21 22 23 --seeds 21 22 23 --split-seed 0
        --batch-size 2 --map-change-tol 0 --labeler csv --surrogate dirichlet_gp --acquisition bald)
KARST_ARGS=()
[ -n "${KARST_CMD:-}" ] && KARST_ARGS=(--karst-cmd "$KARST_CMD")

ok()    { printf '\033[1;32m  OK\033[0m   %s\n' "$*"; }
bad()   { printf '\033[1;31m  FAIL\033[0m %s\n' "$*"; }
info()  { printf '       %s\n' "$*"; }
head_() { printf '\n\033[1;34m==> %s\033[0m  (%s)\n' "$*" "$(date '+%m-%d %H:%M')"; }

[ -x "$PYTHON" ] || { echo "no python at $PYTHON (run setup_msi.sh, or set PYTHON)"; exit 1; }
if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "WARNING: not inside a Slurm allocation (login node?). Start an interactive session first:"
    echo "  srun -A adeshwal -p interactive -N 1 -n 1 -c 6 --mem=64G -t 24:00:00 --pty bash"
    read -r -t 15 -p "continue anyway? [y/N] " answer || answer=n
    [ "$answer" = y ] || exit 1
fi
if [ -n "${KARST_MODULES:-}" ]; then
    # shellcheck disable=SC2086
    module load $KARST_MODULES || { echo "module load $KARST_MODULES failed"; exit 1; }
fi
mkdir -p "$TEST_DIR"
echo "workdirs: $TEST_DIR   workers: $WORKERS   karst: ${KARST_CMD:-$KARST_DIR/bin/karst}"

passed() { [ -f "$TEST_DIR/.passed_$1" ]; }
mark()   { date '+%F %T' > "$TEST_DIR/.passed_$1"; }

#------------------------------------------------------------------ steps
step_unit() {
    head_ "unit tests"
    local log="$TEST_DIR/unit.log"
    if (cd tests && "$PYTHON" -m unittest) > "$log" 2>&1; then
        ok "$(grep -E '^Ran ' "$log")"
    else
        bad "unit tests, see $log:"; grep -E '^(FAIL|ERROR):' "$log" | sed 's/^/       /'; tail -n 3 "$log" | sed 's/^/       /'
        return 1
    fi
}

step_karst() {
    head_ "karst on this node (tools/smoke_test.sh karst)"
    SMOKE_DIR="$TEST_DIR/smoke_karst" SMOKE_KARST_BIN="${KARST_CMD:-$KARST_DIR/bin/karst}" PYTHON="$PYTHON" \
        bash tools/smoke_test.sh karst
}

runtimes() {   # runtimes <workdir>: runtime of the simulations of this replay
    "$PYTHON" - "$1" <<'EOF'
import sys
import pandas as pd
runs = pd.read_csv(f"{sys.argv[1]}/runs.csv")
sims = runs[runs["round"].astype(int) > 0]
t = pd.to_numeric(sims["runtime_s"], errors="coerce").dropna()
print(f"{len(sims)} simulations: " + ", ".join(f"{k} {int(v)}" for k, v in sims["status"].value_counts().items()))
if len(t):
    fmt = lambda x: f"{x / 3600:.1f} h" if x >= 3600 else f"{x / 60:.1f} min"
    print(f"runtime per simulation: min {fmt(t.min())}, median {fmt(t.median())}, max {fmt(t.max())}")
failed = sims[sims["status"] == "failed"]
for r in failed.to_dict("records"):
    print(f"FAILED {r['run_id']}: {r.get('warnings', '')}  ({r['run_dir']})")
EOF
}

replay() {   # replay <name> <rounds>
    local name=$1 rounds=$2 a="$TEST_DIR/$1_A" b="$TEST_DIR/$1_B" rc
    head_ "$name: replay with the real karst, $rounds round(s) x 2 points x 3 seeds"
    if ! "$PYTHON" run_al.py run --workdir "$a" "${COMMON[@]}" --max-rounds "$rounds" --simulator lookup \
            > "$TEST_DIR/$name.A.log" 2>&1; then
        bad "A (CSV only) failed, see $TEST_DIR/$name.A.log"; return 1
    fi
    ok "A (CSV only): $a"
    info "B: $b   log: $TEST_DIR/$name.B.log"
    info "progress (other tmux window): $PYTHON run_al.py status $b"
    "$PYTHON" run_al.py run --workdir "$b" "${COMMON[@]}" --max-rounds "$rounds" --workers "$WORKERS" \
        "${KARST_ARGS[@]}" 2>&1 | tee -a "$TEST_DIR/$name.B.log" | grep -E --line-buffered 'round [0-9]+:|simulations|\[(finished|checkpoint)\]'
    rc=${PIPESTATUS[0]}
    runtimes "$b" | sed 's/^/       /'
    if [ "$rc" -eq 3 ]; then
        bad "session time is running out (walltime checkpoint): start a new session and run this again"; return 1
    elif [ "$rc" -ne 0 ]; then
        bad "B failed (exit $rc), see $TEST_DIR/$name.B.log"; tail -n 15 "$TEST_DIR/$name.B.log" | sed 's/^/       /'; return 1
    fi
    ok "B finished"
    local result
    result=$("$PYTHON" run_al.py compare "$a" "$b")
    if [ $? -eq 0 ]; then
        ok "compare: $(echo "$result" | head -1)"
    else
        bad "compare:"; echo "$result" | sed 's/^/       /'; return 1
    fi
}

step_round1() { replay round1 1; }
step_round3() { replay round3 3; }

#------------------------------------------------------------------ run
started=""
for s in "${STEPS[@]}"; do
    [ "$s" = "$FROM" ] && started=1
    [ -z "$started" ] && continue
    if passed "$s" && [ "$s" != "$FROM" ]; then
        head_ "$s"; ok "already passed ($(cat "$TEST_DIR/.passed_$s")); delete $TEST_DIR/.passed_$s to run it again"
    elif "step_$s"; then
        mark "$s"
    else
        printf '\n\033[1;31mstopped at %s\033[0m (fix it, then: bash tools/interactive_test.sh %s)\n' "$s" "$s"
        exit 1
    fi
    [ "$ONLY" = only ] && break
done
printf '\n\033[1;32mall steps passed\033[0m (%s)\n' "$TEST_DIR"
