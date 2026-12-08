#!/usr/bin/env bash
# run_slurm.sh -- submit a set of simulations to a SLURM cluster, one single-core job per simulation.
#
#   experiments/run_slurm.sh --set SET [--account A] [--partition P] [--qos Q] [--time-factor F]
#                            [--setup "CMD"] [--runs-dir DIR] [--dry-run]
#
#   --set SET        pilot | key | key-lite | opt12 | opt13 | opt14 | all
#   --account/--partition/--qos   passed to sbatch (-A/-p/-q) if given
#   --time-factor F  wall-time limit = F x estimated hours + 1 h (default 2; estimates are from a
#                    2.2 GHz Xeon Silver 4214)
#   --setup "CMD"    shell command run at the top of every job, e.g. activating the environment:
#                    --setup "source ~/miniforge3/etc/profile.d/conda.sh && conda activate slipstream-ae"
#                    (default: none; sbatch exports the submitting shell's environment)
#   --runs-dir DIR   must be on a file system shared with the compute nodes (default: <artifact>/runs)
#   --dry-run        write the job scripts to <runs-dir>/_slurm/ but do not submit them
#
# Each job runs experiments/run_one.sh <id>; finished runs are skipped, so the command can be re-issued
# once the earlier jobs have left the queue (squeue -u $USER); a run still active on a node is not restarted.
# Progress: experiments/status.sh --set SET.
set -uo pipefail
AE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
EXP=$AE/experiments
SET=""; ACCT=""; PART=""; QOS=""; TF=2; SETUP=""; DRY=0; RD=${RUNS_DIR:-$AE/runs}
while [ $# -gt 0 ]; do
    case "$1" in
        --set) SET=$2; shift ;;
        --account) ACCT=$2; shift ;;
        --partition) PART=$2; shift ;;
        --qos) QOS=$2; shift ;;
        --time-factor) TF=$2; shift ;;
        --setup) SETUP=$2; shift ;;
        --runs-dir) RD=$2; shift ;;
        --dry-run) DRY=1 ;;
        -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "run_slurm.sh: unknown option $1" >&2; exit 1 ;;
    esac
    shift
done
[ -n "$SET" ] || { echo "usage: run_slurm.sh --set SET [--account A] [--partition P] ..." >&2; exit 1; }
[ $DRY -eq 1 ] || command -v sbatch >/dev/null || { echo "run_slurm.sh: sbatch not found" >&2; exit 1; }
mkdir -p "$RD/_slurm"; RD=$(cd "$RD" && pwd)

mapfile -t QUEUE < <(python3 "$EXP/exp.py" list --set "$SET" --pending --runs-dir "$RD") || exit 1
echo "set=$SET pending=${#QUEUE[@]} job scripts in $RD/_slurm/"
n=0
for q in "${QUEUE[@]}"; do
    set -- $q; id=$1; hrs=$2; mem=$3
    mins=$(awk -v h="$hrs" -v f="$TF" 'BEGIN{printf "%d", (h*f + 1)*60}')
    js=$RD/_slurm/$id.sbatch
    {
        echo '#!/usr/bin/env bash'
        echo "#SBATCH -J ss_$id"
        echo '#SBATCH -N 1'
        echo '#SBATCH -n 1'
        echo '#SBATCH -c 1'
        echo "#SBATCH --mem=$(( mem * 3 / 2 + 1 ))G"
        echo "#SBATCH -t $mins"
        echo "#SBATCH -o $RD/_slurm/$id.out"
        [ -n "$ACCT" ] && echo "#SBATCH -A $ACCT"
        [ -n "$PART" ] && echo "#SBATCH -p $PART"
        [ -n "$QOS" ] && echo "#SBATCH -q $QOS"
        [ -n "$SETUP" ] && echo "$SETUP"
        echo "bash $EXP/run_one.sh $id --runs-dir $RD"
    } > "$js"
    if [ $DRY -eq 0 ]; then
        sbatch "$js" || { echo "sbatch failed for $id" >&2; exit 1; }
        n=$(( n + 1 ))
    fi
done
[ $DRY -eq 1 ] && echo "dry run: nothing submitted (inspect $RD/_slurm/*.sbatch)" || echo "submitted $n jobs"
