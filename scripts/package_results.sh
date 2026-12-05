#!/bin/bash
# =====================================================================================
#  Bundle everything you need to download (small: no checkpoints) into ONE file:
#       bash scripts/package_results.sh            -> results_bundle_<date>.tar.gz
#       bash scripts/package_results.sh --with-model   (adds the ~350 MB best checkpoint)
#  Contents: results/ (summary, tables, figures, raw logs) + the Slurm logs.
# =====================================================================================
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
python analysis/analyze.py --out_root "$OUT_ROOT" --results "$RESULTS_DIR" || true
STAMP=$(date +%Y%m%d_%H%M)
OUT="$PROJECT_DIR/results_bundle_$STAMP.tar.gz"
EXCL="--exclude=*.pth"
[ "$1" == "--with-model" ] && EXCL=""
tar $EXCL -czf "$OUT" -C "$PROJECT_DIR" "$(basename "$RESULTS_DIR")" logs
echo "Created $OUT ($(du -h "$OUT" | cut -f1)). Download it with MobaXterm's SFTP panel."
