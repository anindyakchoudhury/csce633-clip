#!/bin/bash
# =====================================================================================
#  Activate the Python environment + set paths. Sourced by every job script.
# =====================================================================================
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

# ---- make conda visible inside non-interactive Slurm jobs (they do not read ~/.bashrc) ----
if ! command -v conda >/dev/null 2>&1; then
  for c in "$PROJECT_DIR/.miniforge3/etc/profile.d/conda.sh" "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh" \
           "$HOME/miniforge3/etc/profile.d/conda.sh" "/opt/conda/etc/profile.d/conda.sh"; do
    [ -f "$c" ] && source "$c" && break
  done
fi
if ! command -v conda >/dev/null 2>&1 && [ -f "$HOME/.bashrc" ]; then
  source "$HOME/.bashrc" >/dev/null 2>&1 || true
fi

# ---- activate conda env if conda exists, else the venv created by 00_setup_env.sh ----
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "$ENV_NAME" 2>/dev/null || { [ -f "$PROJECT_DIR/.venv/$ENV_NAME/bin/activate" ] && source "$PROJECT_DIR/.venv/$ENV_NAME/bin/activate"; }
elif [ -f "$PROJECT_DIR/.venv/$ENV_NAME/bin/activate" ]; then
  source "$PROJECT_DIR/.venv/$ENV_NAME/bin/activate"
fi

if [ -n "${SLURM_JOB_ID:-}" ] && ! python -c "import torch" >/dev/null 2>&1; then
  echo "ERROR: python environment '$ENV_NAME' not active (torch not importable). Run scripts/00_setup_env.sh" >&2
  exit 1
fi

export PYTHONPATH="$PROJECT_DIR/bimodal_exps:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=true
export OMP_NUM_THREADS=2               # avoid CPU oversubscription with 8 data-loader workers

# Compute nodes may have no internet: use only the weights cached by 00_setup_env.sh
if [ -n "${SLURM_JOB_ID:-}" ]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi
cd "$PROJECT_DIR"
