#!/bin/bash
# =====================================================================================
#  Whole pipeline on CPU with FAKE data (no GPU, no internet): grid.py -> clip.py ->
#  analyze.py. Numbers are meaningless; this only proves that every code path, log
#  file, table and figure works.   Usage:  bash tests/run_cpu_pipeline.sh [indices]
# =====================================================================================
set -e
cd "$(dirname "$0")/.."
FAKE=${FAKE:-/tmp/fake633}
OUT=${OUT:-/tmp/out633_grid}
RES=${RES:-/tmp/results633}
[ -d "$FAKE/tiny_distilbert" ] || python tests/make_fake_data.py --out "$FAKE"

export PYTHONPATH="$PWD/bimodal_exps"
# overrides appended after the real grid arguments (argparse keeps the last value)
export GRID_EXTRA_ARGS="--random_init --text_encoder $FAKE/tiny_distilbert --tokenizer_path $FAKE/tiny_distilbert \
 --image_res 64 --batch_size_train 16 --batch_size_test 16 --epochs 3 --warmup_epochs 1 --eval_every 1 \
 --zs_eval_max 40 --zs_final_max 60 --zs_num_templates 1 --log_every 2 --ema_decay 0.9 --gamma_decay_epochs 2"
INDICES=${1:-"0 1 2 3 5 7 8 12 13 18"}
for i in $INDICES; do
  python experiments/grid.py run --index "$i" --data_root "$FAKE" --out_root "$OUT" --num_workers 0 > "$OUT.$i.log" 2>&1 \
    && echo "run $i OK" || { echo "run $i FAILED (see $OUT.$i.log)"; tail -20 "$OUT.$i.log"; exit 1; }
done
python analysis/analyze.py --out_root "$OUT" --results "$RES"
ls "$RES" "$RES/figures" "$RES/tables"
