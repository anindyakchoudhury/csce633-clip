#!/bin/bash
# =====================================================================================
#  Smoke test (1 GPU, ~20-30 min): runs each distinct code path for 30 iterations at the
#  REAL batch size (128) and resolution (256), evaluates on small subsets, checks the
#  final-selection/checkpoint code and prints a time-per-run estimate.
#  Output goes to $OUT_ROOT/_smoke (ignored by the analysis).
#  Can also be run interactively on a GPU node:  bash scripts/smoke_test.slurm
# =====================================================================================
#SBATCH --ntasks=1
#SBATCH --nodes=1

source "${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/env.sh"
echo "=== smoke test on $(hostname) | $(date) ==="
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"

python experiments/grid.py smoke --data_root "$DATA_ROOT" --out_root "$OUT_ROOT" --num_workers "$NUM_WORKERS"
STATUS=$?
echo "=== smoke exit code $STATUS | $(date) ==="
exit $STATUS
