#!/usr/bin/env bash
# run_one.sh -- run ONE simulation of experiments/experiments.csv.
#
#   experiments/run_one.sh <id> [--runs-dir DIR] [--force] [--prepare-only]
#
#   <id>            an experiment id, e.g. ss.llama8b.40mb (list them: experiments/exp.py list --set all)
#   --runs-dir DIR  where run directories go (default: $RUNS_DIR or <artifact>/runs)
#   --force         re-run even if the run already finished (or is marked RUNNING by a dead job)
#   --prepare-only  only create the run directory (config + trace links) and print the simulator command,
#                   so it can be run or debugged by hand
#
# Creates <runs-dir>/<id>/ with gpgpusim.config, traces/, and after the run sim_output.txt, Ramulator2 stats,
# time.txt (wall time / peak memory) and STATUS (RUNNING | DONE <cycles> | FAILED <reason>).
# Exit status: 0 = finished with the expected cycle count (or none is defined), 2 = finished with a different
# count, 1 = failed or already running.
set -uo pipefail

AE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
EXP=$AE/experiments
ID=""; RD=${RUNS_DIR:-$AE/runs}; FORCE=0; PREP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --runs-dir) RD=$2; shift ;;
        --force) FORCE=1 ;;
        --prepare-only) PREP=1 ;;
        -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "run_one.sh: unknown option $1" >&2; exit 1 ;;
        *) ID=$1 ;;
    esac
    shift
done
[ -n "$ID" ] || { echo "usage: run_one.sh <id> [--runs-dir DIR] [--force] [--prepare-only]" >&2; exit 1; }
mkdir -p "$RD"; RD=$(cd "$RD" && pwd)
D=$RD/$ID
SIM=$AE/bin/slipstream-sim

MODEL=$(python3 "$EXP/exp.py" get "$ID" model) || exit 1
EXPECT=$(python3 "$EXP/exp.py" get "$ID" expected_cycles)

if [ $FORCE -eq 0 ] && [ -f "$D/STATUS" ]; then
    read -r state rest < "$D/STATUS"
    if [ "$state" = DONE ]; then
        echo "$ID: already finished ($(python3 "$EXP/exp.py" check "$ID" --runs-dir "$RD")); use --force to re-run"
        exit 0
    fi
    if [ "$state" = RUNNING ]; then
        host=$(echo "$rest" | awk '{print $1}'); pid=$(echo "$rest" | awk '{print $2}')
        if [ "$host" = "$(hostname)" ] && kill -0 "$pid" 2>/dev/null; then
            echo "$ID: already running on $host (pid $pid)"; exit 1
        fi
        # on another host (e.g. a SLURM node): a live simulation writes its output every few seconds
        if [ "$host" != "$(hostname)" ] && [ -n "$(find "$D/sim_output.txt" -mmin -10 2>/dev/null)" ]; then
            echo "$ID: running on $host (output updated in the last 10 min); if that job is dead, use --force"; exit 1
        fi
    fi
fi

# ---- run directory: traces + config -----------------------------------------------------------------
rm -rf "$D"; mkdir -p "$D/traces"
T=$AE/traces/$MODEL
if [ -f "$T/kernelslist.g" ]; then          # MoE: two native kernel launches
    cp "$T/kernelslist.g" "$D/traces/kernelslist.g"
    for k in $(grep -v '^#' "$T/kernelslist.g"); do ln -s "$T/$k" "$D/traces/$k"; done
else                                        # dense models: one stitched persistent decode-layer kernel
    [ -f "$T/trace.traceg.xz" ] || { echo "run_one.sh: missing $T/trace.traceg.xz -- run ./download_traces.sh" >&2; exit 1; }
    ln -s "$T/trace.traceg.xz" "$D/traces/kernel-stitched.traceg.xz"
    echo kernel-stitched.traceg.xz > "$D/traces/kernelslist.g"
fi
python3 "$EXP/exp.py" config "$ID" > "$D/gpgpusim.config" || { rm -rf "$D"; exit 1; }

# runtime libraries: Ramulator2 + its wrapper (also in the binary's RPATH), and the C++ runtime of the
# compiler that built the binary (recorded by build.sh) in case the system libstdc++ is older
LIBS=$AE/sim/ramulator2:$AE/sim/accel-sim-framework/gpu-simulator/build/gpgpu-sim/src/gpgpu-sim
[ -f "$AE/bin/runtime_libdir" ] && LIBS=$LIBS:$(cat "$AE/bin/runtime_libdir")
export LD_LIBRARY_PATH=$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

CMD="$SIM -trace traces/kernelslist.g -config gpgpusim.config"
if [ $PREP -eq 1 ]; then
    echo "prepared $D"
    echo "run it with:"
    echo "  cd $D && LD_LIBRARY_PATH=$LIBS $CMD > sim_output.txt 2>&1"
    echo "expected final line: gpu_tot_sim_cycle = $EXPECT"
    exit 0
fi

# ---- run ------------------------------------------------------------------------------------------
[ -x "$SIM" ] || { echo "run_one.sh: $SIM not found -- run ./build.sh first" >&2; exit 1; }
cd "$D"
TIME=(); [ -x /usr/bin/time ] && TIME=(/usr/bin/time -v -o time.txt)
echo "RUNNING $(hostname) $$ $(date '+%F %T')" > STATUS
"${TIME[@]}" $CMD > sim_output.txt 2>&1 &
SPID=$!
trap 'pkill -TERM -P $SPID 2>/dev/null; kill $SPID 2>/dev/null; echo "FAILED killed $(date "+%F %T")" > STATUS; exit 1' INT TERM
wait $SPID; RC=$?
trap - INT TERM

CYC=$(grep -a '^gpu_tot_sim_cycle' sim_output.txt | tail -1 | awk '{print $3}')
if [ $RC -ne 0 ] || [ -z "$CYC" ]; then
    WHY=$(grep -a -m1 -E 'Assertion|Segmentation fault|ICNT_ROUTE_ERR|underflow|ERROR|terminate called' sim_output.txt | cut -c1-200)
    echo "FAILED exit=$RC ${WHY:-no final cycle count} $(date '+%F %T')" > STATUS
    echo "$ID: FAILED (exit $RC) -- see $D/sim_output.txt"
    exit 1
fi
echo "DONE $CYC $(date '+%F %T')" > STATUS
if [ "${EXPECT:-0}" = 0 ]; then
    echo "$ID: DONE $CYC cycles (NEW: no expected value)"
    exit 0
fi
if [ "$CYC" = "$EXPECT" ]; then
    echo "$ID: DONE $CYC cycles (MATCH)"
    exit 0
fi
echo "$ID: DONE $CYC cycles (DIFF: expected $EXPECT)"
exit 2
