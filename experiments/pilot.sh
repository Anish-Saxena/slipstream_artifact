#!/usr/bin/env bash
# pilot.sh -- test the setup with four short Llama-8B simulations (4 cores, ~25 minutes).
#
#   experiments/pilot.sh [--runs-dir DIR]
#
# Runs the HBM-only baseline, ideal-HBF, SlipStream (40 MB) and H3 (40 MB, VA order) on Llama-8B and checks
# that each reproduces the cycle count behind the paper exactly (the simulator is deterministic).
# The three HBF runs are also part of the key set, so they are not repeated later.
# Progress: experiments/status.sh --set pilot -v (in another shell); per-run logs in runs/<id>/sim_output.txt.
set -uo pipefail
AE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bash "$AE/experiments/run_local.sh" --set pilot -j 4 "$@" > /dev/null
echo
if python3 "$AE/experiments/exp.py" status --set pilot -v "$@"; then
    echo
    echo "SETUP TESTED SUCCESSFULLY"
else
    echo
    echo "SETUP TEST FAILED -- see README.md, section 'Test the setup'"
    exit 1
fi
