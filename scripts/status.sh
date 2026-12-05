#!/bin/bash
# =====================================================================================
#  Progress overview:   bash scripts/status.sh
#  Shows the Slurm queue, then per run: epochs done, latest validation score, status.
# =====================================================================================
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

echo "=== Slurm queue ($USER) ==="
squeue -u "$USER" -o "%.18i %.12j %.8T %.10M %.20R" 2>/dev/null || true

echo; echo "=== Runs ==="
python - <<'EOF'
import json, os, sys
sys.path.insert(0, "experiments")
from grid import EXPERIMENTS
out = os.environ["OUT_ROOT"]
print(f"{'run':<22}{'status':<9}{'epoch':>6}{'last score':>11}{'best score':>11}{'hours':>7}")
for e in EXPERIMENTS:
    d = os.path.join(out, e["name"])
    st, ep, last, best, hrs = "pending", "-", "-", "-", "-"
    if os.path.exists(os.path.join(d, "final_metrics.json")):
        f = json.load(open(os.path.join(d, "final_metrics.json")))
        st, best, hrs = "DONE", f"{f['score']:.2f}", f"{f['train_hours']:.1f}"
    if os.path.exists(os.path.join(d, "train_log.jsonl")):
        tl = [json.loads(l) for l in open(os.path.join(d, "train_log.jsonl")) if l.startswith("{")]
        if tl:
            ep = str(tl[-1]["epoch"] + 1); hrs = f"{tl[-1]['elapsed_h']:.1f}"
            st = "DONE" if st == "DONE" else "running"
    if os.path.exists(os.path.join(d, "eval_log.jsonl")):
        ev = [json.loads(l) for l in open(os.path.join(d, "eval_log.jsonl")) if l.startswith("{")]
        if ev:
            last = f"{ev[-1]['score']:.2f}"
            if best == "-":
                best = f"{max(x['score'] for x in ev):.2f}*"
    print(f"{e['name']:<22}{st:<9}{ep:>6}{last:>11}{best:>11}{hrs:>7}")
print("(* = best partial-validation score of an unfinished run)")
EOF
echo; echo "Latest log lines:"; ls -t logs/grid_*.out 2>/dev/null | head -4 | while read f; do echo "--- $f"; tail -2 "$f"; done
