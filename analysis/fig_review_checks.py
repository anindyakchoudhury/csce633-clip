"""
=====================================================================================
 Figure 12 of the report: the three checks we ran after the main grid (tier 4).
=====================================================================================
    python analysis/fig_review_checks.py --results results

Needs the output of analysis/diag_eps.py (results/diag/*.csv) and the copied logs in
results/raw_logs/<run>/eval_log.jsonl, so it also works on a laptop from the downloaded bundle.

Panels:
  (a) SogCLR: mean factor u/(u+eps) by which eps shrinks each anchor's weights
      (1 = eps has no effect). Official code (tau 0.01 and 0.03) vs. eps in the original units
      ("paper's eps", gamma 0.8 and 1). The dashed line applies the official formula along the
      corrected run, as an estimate of what the official code would do after epoch 12.
  (b) iSogCLR rho=8: median of the code's KL estimate per epoch, with log 127 (the batch bound we
      used at first, wrongly) and rho=8. Labels: share of temperatures whose gradient pushes them down.
  (c) Validation score (EMA weights, in-training evaluation) of the four SogCLR variants.
Writes results/figures/fig12_review_checks.png and .pdf
"""
import argparse
import json
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# same palette and style as analyze.py, so the figure matches the other ten
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "font.size": 9, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 2.0})

DIAG_RUNS = ["diag_sogclr", "diag_sogclr_tau003", "diag_isogclr_rho8", "fix_sogclr", "fix_sogclr_gamma1"]


def read_diag(results):
    """Per-epoch diagnostic tables written by diag_eps.py (index = epoch, starting at 0)."""
    d = {}
    for r in DIAG_RUNS:
        p = os.path.join(results, "diag", f"{r}.csv")
        if not os.path.exists(p):
            raise SystemExit(f"[fig12] missing {p}: run analysis/diag_eps.py first")
        d[r] = pd.read_csv(p, index_col=0)
    return d


def ema_curve(results, run):
    """(epochs, scores) of the EMA weights from the in-training evaluation log."""
    p = os.path.join(results, "raw_logs", run, "eval_log.jsonl")
    rows = [json.loads(l) for l in open(p) if l.startswith("{")]
    rows = [r for r in rows if r["model"] == "ema"]
    return [r["epoch"] + 1 for r in rows], [r["score"] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("RESULTS_DIR", "results"))
    a = ap.parse_args()
    d = read_diag(a.results)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))

    # ---- (a) how much eps shrinks the SogCLR weights -------------------------------------------
    p = ax[0]
    ep = lambda r: d[r].index + 1                       # epochs counted from 1, like in the report
    p.plot(ep("diag_sogclr"), d["diag_sogclr"]["diag_fac_mean"], color=PALETTE[0], marker="o", ms=3,
           label="official code, tau=0.01, gamma=0.8")
    p.plot(ep("fix_sogclr"), d["fix_sogclr"]["diag_fac_mean"], color=PALETTE[0], ls="--", lw=1.5,
           label="official formula, estimated (ep 13-30)")
    p.plot(ep("diag_sogclr_tau003"), d["diag_sogclr_tau003"]["diag_fac_mean"], color=PALETTE[1], marker="o",
           ms=3, label="official code, tau=0.03")
    p.plot(ep("fix_sogclr"), d["fix_sogclr"]["diag_fac_used_mean"], color=PALETTE[2], marker="o", ms=3,
           label="paper's eps, gamma=0.8")
    p.plot(ep("fix_sogclr_gamma1"), d["fix_sogclr_gamma1"]["diag_fac_used_mean"], color=PALETTE[3],
           marker="o", ms=3, label="paper's eps, gamma=1")
    p.set_ylim(-0.02, 1.05)
    p.set_xlabel("epoch"); p.set_ylabel("mean of u/(u+eps)")
    p.set_title("(a) Weight kept after the eps in SogCLR"); p.legend(loc="lower left")

    # ---- (b) iSogCLR rho=8: KL estimate vs. the target ------------------------------------------
    p = ax[1]; g = d["diag_isogclr_rho8"]
    p.plot(g.index + 1, g["diag_kl_est_median"], color=PALETTE[2], marker="o", ms=3, label="median estimated KL")
    p.axhline(4.84, color="#666666", ls=":", lw=1)
    p.text(1.0, 4.99, "log 127 (batch bound)", fontsize=7.5, color="#444444")
    p.axhline(8.0, color="#666666", ls="--", lw=1)
    p.text(1.0, 8.15, "rho = 8", fontsize=7.5, color="#444444")
    for k in [0, 2, 5, 8, 11]:                           # label a few epochs, not every point
        if k in g.index:
            p.annotate(f"{g.loc[k, 'diag_frac_tw_pos'] * 100:.0f}%", (k + 1, g.loc[k, "diag_kl_est_median"]),
                       textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7, color="#444444")
    p.set_xlabel("epoch"); p.set_ylabel("estimated KL(p || uniform)")
    p.set_ylim(0, 9); p.set_xlim(0.5, 12.5)
    p.set_title("(b) iSogCLR, rho=8: KL estimate vs. target"); p.legend(loc="center right")
    p.text(0.98, 0.04, "% = temperatures being pushed down", transform=p.transAxes, ha="right",
           fontsize=7, color="#444444")

    # ---- (c) validation score of the four SogCLR variants --------------------------------------
    p = ax[2]
    for i, (r, lab) in enumerate([("sogclr_adamw", "official eps, gamma=0.8 (baseline)"),
                                  ("sogclr_gamma1", "official eps, gamma=1"),
                                  ("fix_sogclr", "paper's eps, gamma=0.8"),
                                  ("fix_sogclr_gamma1", "paper's eps, gamma=1")]):
        x, y = ema_curve(a.results, r)
        p.plot(x, y, color=PALETTE[i], marker="o", ms=3, label=lab)
    p.set_xlabel("epoch"); p.set_ylabel("project score (%)")
    p.set_title("(c) Validation score, EMA weights"); p.legend(loc="lower right")

    fig.tight_layout()
    os.makedirs(os.path.join(a.results, "figures"), exist_ok=True)
    for ext in ["png", "pdf"]:
        out = os.path.join(a.results, "figures", f"fig12_review_checks.{ext}")
        fig.savefig(out, bbox_inches="tight")
        print("[fig12] wrote", out)


if __name__ == "__main__":
    main()
