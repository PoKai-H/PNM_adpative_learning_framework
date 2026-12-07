#!/bin/bash
#==========================================================================
#  tools/smoke_test.sh - quick checks before the real (long) AL runs on MSI
#
#  Level 1 "karst": one PD simulation, exactly the task's config but on a 20x20 network.
#     Checks the binary, its shared libraries, the config keys and the output files.
#     Runs right here (login node / interactive session), usually 1-2 minutes.
#  Level 2 "slurm": the 3-round replay through the real Slurm path (controller chain + job arrays)
#     with the fake karst (tools/karst_stub.py) and tiny jobs, then `compare` with the CSV-only run.
#     Checks sbatch, job arrays, --dependency chaining, paths, the env and the selection.
#
#  Usage (from anywhere; it works in the repo root):
#     bash tools/smoke_test.sh            # both levels
#     bash tools/smoke_test.sh karst      # level 1 only
#     bash tools/smoke_test.sh slurm      # level 2 only
#
#  Environment:
#     KARST_DIR         karst install folder (default: ../pnm_install/karst-3.0-fracture-redissolution_rediss-lagged-precipitation)
#     SMOKE_KARST_BIN   binary to test in level 1 (default: $KARST_DIR/bin/karst)
#     PYTHON            python of the framework env (default: ./env/bin/python)
#     SBATCH_ACCOUNT    Slurm account for every job (default: adeshwal; sbatch reads it like -A, and the
#                       controller and its simulation arrays inherit it)
#     SIM_SBATCH_ARGS   extra sbatch options for the simulation jobs (default: "--time=00:05:00 --mem=1G")
#     CTL_SBATCH_ARGS   extra sbatch options for the first controller job (default: "--time=00:20:00 --mem=4G")
#     SMOKE_WAIT_MIN    how long level 2 waits for the chain to finish (default: 60 minutes)
#     SMOKE_DIR         where test folders go (default: smoke/<date_time>)
#==========================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
LEVEL=${1:-all}
case "$LEVEL" in all|karst|slurm) ;; *) echo "usage: bash tools/smoke_test.sh [all|karst|slurm]"; exit 2 ;; esac

export KARST_DIR=${KARST_DIR:-$(dirname "$REPO")/pnm_install/karst-3.0-fracture-redissolution_rediss-lagged-precipitation}
KARST_BIN=${SMOKE_KARST_BIN:-$KARST_DIR/bin/karst}
PYTHON=${PYTHON:-$REPO/env/bin/python}
SIM_SBATCH_ARGS=${SIM_SBATCH_ARGS:---time=00:05:00 --mem=1G}
CTL_SBATCH_ARGS=${CTL_SBATCH_ARGS:---time=00:20:00 --mem=4G}
SMOKE_WAIT_MIN=${SMOKE_WAIT_MIN:-60}
export SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-adeshwal}
SMOKE_DIR=${SMOKE_DIR:-$REPO/smoke/$(date +%Y%m%d_%H%M%S)}

ok()   { printf '\033[1;32m  OK\033[0m   %s\n' "$*"; }
bad()  { printf '\033[1;31m  FAIL\033[0m %s\n' "$*"; FAILURES=$((FAILURES + 1)); }
info() { printf '       %s\n' "$*"; }
head_() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
FAILURES=0

[ -x "$PYTHON" ] || { echo "no python at $PYTHON (run setup_msi.sh, or set PYTHON)"; exit 1; }
mkdir -p "$SMOKE_DIR"
echo "test folders: $SMOKE_DIR"

#------------------------------------------------------------- level 1: karst
level_karst() {
    head_ "Level 1: one PD simulation with the real karst (20x20 network)"
    if [ ! -x "$KARST_BIN" ]; then
        bad "no karst binary at $KARST_BIN (set KARST_DIR)"; return
    fi
    ok "binary: $KARST_BIN"
    if command -v ldd >/dev/null && ldd "$KARST_BIN" 2>/dev/null | grep -q "not found"; then
        bad "missing shared libraries (load the gcc module karst was built with):"
        ldd "$KARST_BIN" | grep "not found" | sed 's/^/       /'
        return
    fi

    local dir="$SMOKE_DIR/karst"
    mkdir -p "$dir"
    # the task's base config + overrides for (Pe, DaII) = (1, 1), seed 21, then a small network
    "$PYTHON" - "$dir/config.txt" <<'EOF' || { bad "could not write config.txt"; return; }
import sys
sys.path.insert(0, ".")
from tasks import get_task
from pnm_al.karst_io import format_karst_value
t = get_task("pd")
lines = [f"{k} = {format_karst_value(k, v)}" for k, v in t.overrides({"Pe": 1.0, "DaII": 1.0}, 21).items()]
open(sys.argv[1], "w").write(t.base_config.read_text().rstrip("\n") + "\n\n" + "\n".join(lines)
                             + "\nN_x = 20\nN_y = 20\n")
EOF
    info "config: $dir/config.txt"

    local limit="" start=$SECONDS rc
    command -v timeout >/dev/null && limit="timeout 900"
    (cd "$dir" && $limit "$KARST_BIN" -C config.txt -V single_run -P 0 > run_output.txt 2> run_errors.txt)
    rc=$?
    if [ "$rc" -ne 0 ]; then
        bad "karst exit code $rc after $((SECONDS - start)) s; last lines of run_errors.txt:"
        tail -n 15 "$dir/run_errors.txt" | sed 's/^/       /'
        return
    fi
    ok "karst finished in $((SECONDS - start)) s"

    # parse complaints: only names the base config already had (karst ignored them in the original runs too)
    local report n_bad
    report=$("$PYTHON" - "$dir" <<'EOF'
import re, sys
from pathlib import Path
sys.path.insert(0, ".")
from tasks import get_task
from pnm_al.karst_io import known_config_keys, parse_karst_config
t = get_task("pd")
expected = {"d_min"}
if t.setup_cc.exists():
    _, probs = parse_karst_config(t.base_config.read_text(), known_config_keys(t.setup_cc))
    expected = {m.group(1) for p in probs if (m := re.search(r'name "([^"]+)"', p))}
lines = [l for l in (Path(sys.argv[1]) / "run_errors.txt").read_text(errors="replace").splitlines()
         if l.startswith("Problem with parsing")]
base_lines = len(t.base_config.read_text().rstrip("\n").splitlines())   # our lines come after these
def from_base(line):
    name, number = re.search(r'name "([^"]+)"', line), re.search(r"line(?: nr)? (\d+)", line)
    return (name and name.group(1) in expected) or (number and int(number.group(1)) <= base_lines)
n_base = sum(map(bool, map(from_base, lines)))
print(f"{n_base} complaint(s) about base-config lines (expected; keys karst ignores: {', '.join(sorted(expected)) or 'none'})")
for l in lines:
    if not from_base(l):
        print("UNEXPECTED " + l)
EOF
)
    info "$(echo "$report" | head -1)"
    n_bad=$(echo "$report" | grep -c '^UNEXPECTED')
    if [ "$n_bad" -eq 0 ]; then
        ok "config keys: no unexpected 'Problem with parsing' lines"
    else
        bad "karst ignored $n_bad config line(s) of ours:"
        echo "$report" | grep '^UNEXPECTED' | sed 's/^UNEXPECTED /       /'
    fi

    local f
    for f in time_evolution.out pattern_analysis.out; do
        if [ -s "$dir/$f" ]; then ok "$f ($(grep -vc '^#' "$dir/$f") data rows)"; else bad "$f missing or empty"; fi
    done
}

#------------------------------------------------------------- level 2: slurm
level_slurm() {
    head_ "Level 2: 3-round replay through the Slurm controller chain (fake karst, tiny jobs)"
    command -v sbatch >/dev/null || { bad "sbatch not found (run this on MSI)"; return; }
    local a="$SMOKE_DIR/replay_A" b="$SMOKE_DIR/replay_B"
    local common=(--task pd --pool csv --init-points 4 --init-seeds 21 22 23 --seeds 21 22 23 --split-seed 0
                  --batch-size 2 --max-rounds 3 --map-change-tol 0 --labeler csv
                  --surrogate dirichlet_gp --acquisition bald)

    if "$PYTHON" run_al.py run --workdir "$a" "${common[@]}" --simulator lookup > "$SMOKE_DIR/replay_A.log" 2>&1; then
        ok "A (CSV only) finished: $a"
    else
        bad "A failed, see $SMOKE_DIR/replay_A.log"; return
    fi

    mkdir -p slurm_logs
    local job
    # shellcheck disable=SC2086
    job=$(sbatch --parsable $CTL_SBATCH_ARGS slurm/al_controller.sbatch --workdir "$b" "${common[@]}" \
          --karst-cmd "$PYTHON $REPO/tools/karst_stub.py" --sim-sbatch-args "$SIM_SBATCH_ARGS") \
        || { bad "sbatch of the controller failed"; return; }
    job=${job%%;*}
    ok "submitted controller job $job (account $SBATCH_ACCOUNT, B: $b)"
    info "waiting up to $SMOKE_WAIT_MIN min; progress: $PYTHON run_al.py status $b"

    local deadline=$((SECONDS + 60 * SMOKE_WAIT_MIN)) idle=0 finished=""
    while [ $SECONDS -lt $deadline ]; do
        sleep 30
        if [ -f "$b/state.json" ] && "$PYTHON" -c "import json,sys; sys.exit(0 if json.load(open('$b/state.json'))['finished'] else 1)"; then
            finished=1; break
        fi
        if [ -z "$(squeue -h -u "$USER" -n pnm_al_ctl,karst -o %i 2>/dev/null)" ]; then
            idle=$((idle + 1))                     # nothing queued or running for us, and not finished
            if [ $idle -ge 2 ]; then break; fi
        else
            idle=0
        fi
    done
    if [ -z "$finished" ]; then
        bad "B did not finish (chain broken or still waiting). Last controller log:"
        local last
        last=$(ls -t slurm_logs/pnm_al_ctl_*.out 2>/dev/null | head -1)
        [ -n "$last" ] && tail -n 25 "$last" | sed 's/^/       /'
        info "status: $PYTHON run_al.py status $b"
        return
    fi
    ok "B finished through $(ls "$b"/sims/round_*/runs.txt 2>/dev/null | wc -l | tr -d ' ') job array(s)"

    local result
    result=$("$PYTHON" run_al.py compare "$a" "$b")
    if [ $? -eq 0 ]; then
        ok "compare: $(echo "$result" | head -1)"
    else
        bad "compare:"; echo "$result" | sed 's/^/       /'
    fi
}

[ "$LEVEL" = all ] || [ "$LEVEL" = karst ] && level_karst
[ "$LEVEL" = all ] || [ "$LEVEL" = slurm ] && level_slurm

echo
if [ "$FAILURES" -eq 0 ]; then
    printf '\033[1;32mall checks passed\033[0m (%s)\n' "$SMOKE_DIR"
else
    printf '\033[1;31m%d check(s) failed\033[0m (%s)\n' "$FAILURES" "$SMOKE_DIR"
fi
exit $(( FAILURES > 0 ))
