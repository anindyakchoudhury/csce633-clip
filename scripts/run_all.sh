#!/bin/bash
# =====================================================================================
#  THE ONE COMMAND  (run on the Olympus login node, from the project folder):
#
#       bash scripts/run_all.sh                 # smoke test -> all runs -> analysis
#       bash scripts/run_all.sh --skip-smoke    # if the smoke test already passed
#       TIERS=1 bash scripts/run_all.sh         # only the required tier-1 runs
#       ARRAY=8-19 bash scripts/run_all.sh --skip-smoke   # only some grid indices
#
#  What it submits:
#   1. smoke_test.slurm  (~20-30 min, 1 GPU): every code path for 30 iterations at the
#      real batch size + a speed estimate. If it FAILS, nothing else starts
#      (dependency afterok + kill-on-invalid-dep).
#   2. train_array.slurm  as a Slurm job ARRAY, one task per run in experiments/grid.py,
#      at most $MAX_PARALLEL at the same time, in priority order (tier 1 first).
#      Every task refreshes results/ (tables + figures) when it finishes.
#  Re-running this script is SAFE: finished runs are skipped, interrupted runs resume.
# =====================================================================================
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$PROJECT_DIR/logs" "$OUT_ROOT" "$RESULTS_DIR"

SKIP_SMOKE=0
[ "$1" == "--skip-smoke" ] && SKIP_SMOKE=1

N=$(python experiments/grid.py count --tiers "$TIERS")
echo "Project : $PROJECT_DIR"
echo "Data    : $DATA_ROOT"
echo "Outputs : $OUT_ROOT"
echo "Runs    : $N (tiers $TIERS), at most $MAX_PARALLEL in parallel"
echo "Slurm   : $(sbatch_common) --time=$TIME_PER_RUN"
python experiments/grid.py list --tiers "$TIERS"

# Export only what the jobs need (paths + settings); the jobs re-source env.sh anyway
# NOTE: values containing commas (TIERS=1,2,3) must NOT be listed here - Slurm splits --export at commas.
# They reach the job through "ALL" (config.sh exports them) and through the TIERS_PLUS copy below.
export TIERS_PLUS="${TIERS//,/+}"
EXPORTS="ALL,PROJECT_DIR=$PROJECT_DIR,DATA_ROOT=$DATA_ROOT,OUT_ROOT=$OUT_ROOT,RESULTS_DIR=$RESULTS_DIR,TIERS_PLUS=$TIERS_PLUS,NUM_WORKERS=$NUM_WORKERS"
ARRAY="${ARRAY:-0-$((N - 1))}"            # e.g. ARRAY=8-19 bash scripts/run_all.sh --skip-smoke
SBATCH="sbatch"
[ "${DRY_RUN:-0}" == "1" ] && SBATCH="echo sbatch"

DEP=""
if [ $SKIP_SMOKE -eq 0 ]; then
  SMOKE=$($SBATCH --parsable $(sbatch_common) --time=02:00:00 --job-name=clip_smoke \
          --output="$PROJECT_DIR/logs/smoke_%j.out" --export="$EXPORTS" scripts/smoke_test.slurm)
  echo "Submitted smoke test: job $SMOKE   (log: logs/smoke_$SMOKE.out)"
  DEP="--dependency=afterok:$SMOKE --kill-on-invalid-dep=yes"
fi

ARR=$($SBATCH --parsable $(sbatch_common) --time="$TIME_PER_RUN" --job-name=clip_grid $DEP \
      --array="$ARRAY"%"$MAX_PARALLEL" --output="$PROJECT_DIR/logs/grid_%A_%a.out" \
      --export="$EXPORTS" scripts/train_array.slurm)
echo "Submitted training array: job $ARR  (tasks $ARRAY, logs: logs/grid_${ARR}_<task>.out)"
echo "$ARR" > "$PROJECT_DIR/logs/last_array_job_id"

cat <<EOF

=====================================================================
 Monitor :  bash scripts/status.sh
 Results :  results/summary.md, results/figures/, results/tables/
            (refreshed automatically every time a run finishes;
             run 'bash scripts/analyze_now.sh' to refresh manually)
 Download:  bash scripts/package_results.sh  -> results_bundle_<date>.tar.gz
 Cancel  :  scancel $ARR            (finished runs are kept; re-run this script to continue)
 Drop tier 3 if short on time: scancel ${ARR}_[15-19]
=====================================================================
EOF
