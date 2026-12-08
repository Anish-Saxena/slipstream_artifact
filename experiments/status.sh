#!/usr/bin/env bash
# status.sh -- progress of a set of simulations.
#
#   experiments/status.sh --set SET [--shard I/K] [--runs-dir DIR] [-v]
#
# Counts runs as MATCH (finished with the expected cycle count), DIFF (finished, different count),
# FAILED, RUNNING or PENDING, and lists every DIFF/FAILED run (-v lists all runs).
# Exit status 0 means every run of the set finished with the expected cycle count.
AE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ $# -gt 0 ] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; python3 "$AE/experiments/exp.py" sets; exit 1; }
exec python3 "$AE/experiments/exp.py" status "$@"
