#!/bin/bash
# Refresh results/ (tables, figures, summary, best model) from whatever has finished so far.
# Light-weight (a few seconds of CPU) -> fine on the login node.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
python analysis/analyze.py --out_root "$OUT_ROOT" --results "$RESULTS_DIR"
