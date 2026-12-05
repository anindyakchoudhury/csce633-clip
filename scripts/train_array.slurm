#!/bin/bash
# =====================================================================================
#  One task of the training array = one run of experiments/grid.py
#  (submitted by run_all.sh; resources are given on the sbatch command line)
#  SLURM_ARRAY_TASK_ID -> index into the grid (tier order).
# =====================================================================================
#SBATCH --ntasks=1
#SBATCH --nodes=1

source "$PROJECT_DIR/scripts/env.sh"
# Slurm's --export splits at commas -> TIERS is passed as TIERS_PLUS (e.g. 1+2+3)
if [ -n "${TIERS_PLUS:-}" ]; then export TIERS="${TIERS_PLUS//+/,}"; fi
echo "tiers: $TIERS"

echo "=== task $SLURM_ARRAY_TASK_ID on $(hostname) | job $SLURM_JOB_ID | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# ---- train (skips automatically if this run already finished; resumes if interrupted) ----
python experiments/grid.py run --index "$SLURM_ARRAY_TASK_ID" --tiers "$TIERS" \
       --data_root "$DATA_ROOT" --out_root "$OUT_ROOT" --num_workers "$NUM_WORKERS"
STATUS=$?
echo "=== training exit code: $STATUS | $(date) ==="

# ---- refresh tables / figures / summary / best model with everything finished so far ----
python analysis/analyze.py --out_root "$OUT_ROOT" --results "$RESULTS_DIR" || echo "analysis failed (non-fatal)"
exit $STATUS
