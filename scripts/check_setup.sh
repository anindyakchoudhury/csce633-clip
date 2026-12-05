#!/bin/bash
# =====================================================================================
#  Sanity checks before launching (login node):   bash scripts/check_setup.sh
#  Prints the Slurm partitions / your QOS so you can fix scripts/config.sh,
#  and checks the Python env, cached weights and data.
# =====================================================================================
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

echo "================ Slurm ================"
echo "--- partitions (look for the GPU one, e.g. gpu / gpu-research):"
sinfo -s 2>/dev/null || echo "sinfo not available"
echo "--- GPU types per node (use in GRES, e.g. gpu:a100:1):"
sinfo -o "%P %N %G" 2>/dev/null | grep -i gpu | head -20
echo "--- your QOS / associations:"
sacctmgr -n show assoc user="$USER" format=account%20,partition%20,qos%60 2>/dev/null || true
echo "--- current config: PARTITION=$PARTITION QOS=$QOS GRES=$GRES CPUS=$CPUS_PER_GPU MEM=$MEM MAX_PARALLEL=$MAX_PARALLEL"
echo "--- test submission (nothing is queued):"
sbatch --test-only $(sbatch_common) -t 00:10:00 --wrap="hostname" 2>&1 | tail -2

echo "================ Python ================"
python - <<'EOF'
import torch, timm, transformers, matplotlib, pandas
print("torch", torch.__version__, "| timm", timm.__version__, "| transformers", transformers.__version__)
import os
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
try:
    timm.create_model("resnet50", pretrained=True); print("resnet50 weights cached: OK")
except Exception as e:
    print("resnet50 weights NOT cached -> run scripts/00_setup_env.sh :", e)
try:
    from transformers import AutoModel, AutoTokenizer
    AutoTokenizer.from_pretrained("distilbert-base-uncased"); AutoModel.from_pretrained("distilbert-base-uncased")
    print("distilbert weights cached: OK")
except Exception as e:
    print("distilbert NOT cached -> run scripts/00_setup_env.sh :", e)
EOF

echo "================ Data ================"
for p in clip_train/cc3m_train_subset.json clip_train/coco_val.json datasets/cc3m_subset_100k \
         datasets/mscoco_val/mscoco_val2014_subset_5k datasets/imagenet/val; do
  [ -e "$DATA_ROOT/$p" ] && echo "  OK      $DATA_ROOT/$p" || echo "  MISSING $DATA_ROOT/$p"
done
echo "================ Grid ================"
python experiments/grid.py list --tiers "$TIERS"
df -h "$OUT_ROOT" 2>/dev/null | tail -1 | awk '{print "free disk at OUT_ROOT: "$4}'
