#!/usr/bin/env bash
# run_local.sh -- run a set of simulations on this machine (no job scheduler needed).
#
#   experiments/run_local.sh --set SET [-j JOBS] [--mem-gb GB] [--shard I/K] [--runs-dir DIR] [--dry-run]
#
#   --set SET     pilot | key | key-lite | opt12 | opt13 | opt14 | all   (sizes: experiments/exp.py sets)
#   -j JOBS       simulations at once (default: number of cores); each simulation is single-threaded
#   --mem-gb GB   memory budget for concurrent simulations (default: 90% of RAM); a run starts only if its
#                 estimated footprint (experiments.csv: est_mem_gb) fits
#   --shard I/K   run only part I of K of the set, to spread one set over K machines without a scheduler
#                 (start the same command with 1/K, 2/K, ... K/K on each machine; shards are disjoint and
#                 balanced by estimated run time)
#   --runs-dir    where run directories go (default: $RUNS_DIR or <artifact>/runs; must be shared if sharded)
#   --dry-run     print what would run
#
# Runs start longest-first. Finished runs are skipped, so the command can be re-issued after an
# interruption. Progress: experiments/status.sh --set SET.  Log: <runs-dir>/_logs/.
# Long sets survive a closed terminal if started as:  nohup experiments/run_local.sh --set key -j 40 &
set -uo pipefail

AE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
EXP=$AE/experiments
SET=""; JOBS=$(nproc 2>/dev/null || echo 4); SHARD=""; DRY=0; RD=${RUNS_DIR:-$AE/runs}
MEM=$(awk '/MemTotal/{printf "%d", $2/1048576*0.9}' /proc/meminfo)
while [ $# -gt 0 ]; do
    case "$1" in
        --set) SET=$2; shift ;;
        -j) JOBS=$2; shift ;;
        --mem-gb) MEM=$2; shift ;;
        --shard) SHARD=$2; shift ;;
        --runs-dir) RD=$2; shift ;;
        --dry-run) DRY=1 ;;
        -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "run_local.sh: unknown option $1" >&2; exit 1 ;;
    esac
    shift
done
[ -n "$SET" ] || { echo "usage: run_local.sh --set SET [-j JOBS] [--mem-gb GB] [--shard I/K]" >&2; exit 1; }
mkdir -p "$RD/_logs"; RD=$(cd "$RD" && pwd)
LOG=$RD/_logs/run_local_${SET}${SHARD:+_shard${SHARD/\//of}}_$(hostname)_$(date +%Y%m%d_%H%M%S).log

ARGS=(--set "$SET" --pending --runs-dir "$RD"); [ -n "$SHARD" ] && ARGS+=(--shard "$SHARD")
mapfile -t QUEUE < <(python3 "$EXP/exp.py" list "${ARGS[@]}") || exit 1
echo "set=$SET${SHARD:+ shard=$SHARD} pending=${#QUEUE[@]} jobs=$JOBS mem-budget=${MEM}GB runs=$RD" | tee "$LOG"
if [ $DRY -eq 1 ]; then
    for q in "${QUEUE[@]}"; do set -- $q; printf '  %-30s est %6s h  %3s GB\n' "$1" "$2" "$3"; done
    exit 0
fi

declare -A PIDMEM=()
USED=0
cleanup() {
    echo "interrupted: stopping running simulations" | tee -a "$LOG"
    for p in "${!PIDMEM[@]}"; do kill "$p" 2>/dev/null; done
    wait; exit 1
}
trap cleanup INT TERM

reap() {   # forget finished runs
    for p in "${!PIDMEM[@]}"; do
        if ! kill -0 "$p" 2>/dev/null; then
            wait "$p" 2>/dev/null
            USED=$(( USED - PIDMEM[$p] )); unset "PIDMEM[$p]"
        fi
    done
}

i=0
while [ $i -lt ${#QUEUE[@]} ]; do
    set -- ${QUEUE[$i]}; id=$1; mem=$3
    reap
    n=${#PIDMEM[@]}
    if [ "$n" -lt "$JOBS" ] && { [ $(( USED + mem )) -le "$MEM" ] || [ "$n" -eq 0 ]; }; then
        echo "$(date '+%F %T') start $id (est ${2} h, ${mem} GB)" >> "$LOG"
        ( bash "$EXP/run_one.sh" "$id" --runs-dir "$RD" >> "$LOG" 2>&1 ) &
        PIDMEM[$!]=$mem; USED=$(( USED + mem )); i=$(( i + 1 ))
    else
        sleep 5
    fi
done
while [ ${#PIDMEM[@]} -gt 0 ]; do reap; sleep 5; done
echo "$(date '+%F %T') all runs of this invocation finished" | tee -a "$LOG"
python3 "$EXP/exp.py" status --set "$SET" ${SHARD:+--shard "$SHARD"} --runs-dir "$RD" | tee -a "$LOG"
