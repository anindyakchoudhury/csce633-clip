#!/bin/bash
# =====================================================================================
#  THE ONLY FILE YOU SHOULD NEED TO EDIT.  (sourced by every other script)
#  Check the Slurm names with:   bash scripts/check_setup.sh
# =====================================================================================

# ---- project location (auto-detected: the folder that contains scripts/) ----
export PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ---- where the data lives: must contain  datasets/  and  clip_train/  (see README) ----
#      Put it on scratch, e.g. /mnt/shared-scratch/<PI>/<netid>/clip633_data
export DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR/data}"

# ---- where checkpoints + logs of every run go (~0.4 GB per finished run, ~1.5 GB while running) ----
export OUT_ROOT="${OUT_ROOT:-$PROJECT_DIR/output}"

# ---- small, downloadable results (tables, figures, summary, best model) ----
export RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/results}"

# ---- Python environment ----
export ENV_NAME="${ENV_NAME:-clip633}"           # conda env name (or venv folder name)

# ---- Slurm settings for Olympus (verify with check_setup.sh) ----
#   Olympus docs: research GPU QOS "olympus-research-gpu" (max 4 GPUs / 32 CPUs per user, 4 days)
#   on partition "gpu-research"  (older docs call the partition "gpu").
export PARTITION="${PARTITION:-gpu-research}"
export QOS="${QOS:-olympus-research-gpu}"        # set to "" to omit --qos
export GRES="${GRES:-gpu:1}"                     # e.g. gpu:a100:1 to force A100s (if gres types are defined)
export CPUS_PER_GPU="${CPUS_PER_GPU:-8}"         # Olympus asks for 8 CPUs per GPU
export MEM="${MEM:-48G}"
export TIME_PER_RUN="${TIME_PER_RUN:-1-00:00:00}" # 24 h wall-clock limit per training run (resume handles overruns)
export MAX_PARALLEL="${MAX_PARALLEL:-4}"          # runs on the GPUs at the same time (QOS limit = 4)

# ---- which tiers of experiments/grid.py to run (1 = required, 2 = proposed, 3 = seeds/extras) ----
export TIERS="${TIERS:-1,2,3}"

# ---- data-loader workers per run (= CPUs per GPU) ----
export NUM_WORKERS="${NUM_WORKERS:-$CPUS_PER_GPU}"

# ---- caches for pretrained weights (downloaded once by 00_setup_env.sh on the login node) ----
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$PROJECT_DIR/.cache/torch"

# Build the common sbatch options (used by run_all.sh)
sbatch_common() {
  local opts="--partition=$PARTITION --gres=$GRES --cpus-per-task=$CPUS_PER_GPU --mem=$MEM"
  if [ -n "$QOS" ]; then opts="$opts --qos=$QOS"; fi
  echo "$opts"
}
