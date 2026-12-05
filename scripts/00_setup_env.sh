#!/bin/bash
# =====================================================================================
#  STEP 0 (run ONCE on the Olympus LOGIN node, it needs internet):
#     bash scripts/00_setup_env.sh
#  1. creates the Python environment (conda if available, otherwise venv)
#  2. installs the pinned requirements (same versions as the official course repo)
#  3. pre-downloads the pretrained ResNet-50 (timm) and DistilBERT (HuggingFace)
#     weights into .cache/ so the GPU jobs can run offline
# =====================================================================================
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
cd "$PROJECT_DIR"

# ---- Olympus login node has only Python 3.6 and no conda -> install Miniforge (conda-forge,
#      free, no admin rights) INSIDE the project folder on scratch (not in the small home quota) ----
MINIFORGE="$PROJECT_DIR/.miniforge3"
if ! command -v conda >/dev/null 2>&1; then
  if [ ! -f "$MINIFORGE/etc/profile.d/conda.sh" ]; then
    echo "[setup] conda not found -> installing Miniforge into $MINIFORGE (~2 min)"
    rm -rf "$PROJECT_DIR/.venv"            # remove the broken Python-3.6 venv of a previous attempt
    mkdir -p "$PROJECT_DIR/.cache"
    INST="$PROJECT_DIR/.cache/Miniforge3-Linux-x86_64.sh"
    URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    curl -fsSL -o "$INST" "$URL" || wget -q -O "$INST" "$URL"
    bash "$INST" -b -p "$MINIFORGE"
    rm -f "$INST"
  fi
  source "$MINIFORGE/etc/profile.d/conda.sh"
fi

echo "[setup] using conda env '$ENV_NAME' (Python 3.10)"
eval "$(conda shell.bash hook)"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" python=3.10
fi
conda activate "$ENV_NAME"
python --version

python -m pip install --upgrade pip
pip install -r requirements.txt

echo "[setup] pre-downloading pretrained weights into $HF_HOME"
mkdir -p "$HF_HOME" "$TORCH_HOME"
python - <<'EOF'
import timm, torch
from transformers import AutoModel, AutoTokenizer
m = timm.create_model("resnet50", pretrained=True)
print("timm resnet50 ok:", sum(p.numel() for p in m.parameters()) / 1e6, "M params")
AutoTokenizer.from_pretrained("distilbert-base-uncased")
t = AutoModel.from_pretrained("distilbert-base-uncased")
print("distilbert ok:", sum(p.numel() for p in t.parameters()) / 1e6, "M params")
print("torch", torch.__version__, "| cuda build", torch.version.cuda)
EOF
echo "[setup] DONE. Next: bash scripts/01_download_data.sh"
