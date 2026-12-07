"""
=====================================================================================
 Epsilon / temperature diagnostics (tier-4 runs).
=====================================================================================
    python analysis/diag_eps.py --out_root output --results results

Reads the iteration logs of the diagnostic runs and prints, per epoch:
  * SogCLR: mean factor s/(s+eps) of the OFFICIAL code (1 = no effect, 0 = gradient wiped out),
    the share of samples whose weights are shrunk by more than half / by 100x, the median
    gap b_i - (current hardest x_i), and the sum of the weights (should be ~1)
  * iSogCLR: share of samples where the 1e-14 clamp is active, share of positive tau-gradients
    (estimated rho - KL > 0 -> tau shrinks), median estimated KL
  * fixed-eps runs: the factor actually used (should be ~1) and, when finished, the final score
Writes results/diag/diag_eps_table.md|.csv and results/figures/fig11_eps_diagnostic.png|.pdf
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "font.size": 9, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2.0})

RUNS = ["diag_sogclr", "diag_sogclr_tau003", "diag_isogclr_rho8", "fix_sogclr", "fix_sogclr_gamma1"]
LABEL = {"diag_sogclr": "SogCLR tau=0.01 (official eps)", "diag_sogclr_tau003": "SogCLR tau=0.03 (official eps)",
         "diag_isogclr_rho8": "iSogCLR rho=8", "fix_sogclr": "SogCLR tau=0.01, eps fixed",
         "fix_sogclr_gamma1": "SogCLR tau=0.01, eps fixed, gamma=1"}


def load(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in open(path) if l.startswith("{")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=os.environ.get("OUT_ROOT", "output"))
    ap.add_argument("--results", default=os.environ.get("RESULTS_DIR", "results"))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.results, "diag"), exist_ok=True)
    os.makedirs(os.path.join(a.results, "figures"), exist_ok=True)

    per_epoch = {}
    for r in RUNS:
        it = load(os.path.join(a.out_root, r, "iter_log.jsonl"))
        if not len(it):
            print(f"[diag] {r}: no log yet")
            continue
        it = it.drop_duplicates("global_step", keep="last")
        cols = [c for c in it.columns if c.startswith("diag_")] + ["loss", "tau_img"]
        g = it.groupby("epoch")[cols].mean()
        per_epoch[r] = g
        g.round(5).to_csv(os.path.join(a.results, "diag", f"{r}.csv"))

    if not per_epoch:
        print("[diag] nothing to analyse yet"); return

    # ---------------- compact table (selected epochs) ----------------
    lines = ["| run | epoch | factor (official eps) | frac factor<0.5 | frac factor<0.01 | median gap b-x | "
             "weight sum | factor used | clamp active | frac tau-grad>0 | median KL est | loss |",
             "|" + "---|" * 12]
    for r, g in per_epoch.items():
        for e in [0, 1, 2, 5, 8, 11, 17, 23, 29]:
            if e not in g.index:
                continue
            row = g.loc[e]
            f = lambda k, nd=3: (f"{row[k]:.{nd}f}" if k in row and pd.notna(row[k]) else "-")
            lines.append(f"| {r} | {e + 1} | {f('diag_fac_mean')} | {f('diag_frac_fac_lt_0.5')} | "
                         f"{f('diag_frac_fac_lt_0.01')} | {f('diag_gap_median', 1)} | {f('diag_wsum_mean')} | "
                         f"{f('diag_fac_used_mean')} | {f('diag_frac_clamped')} | {f('diag_frac_tw_pos')} | "
                         f"{f('diag_kl_est_median', 2)} | {f('loss', 4)} |")
    table = "\n".join(lines)
    open(os.path.join(a.results, "diag", "diag_eps_table.md"), "w").write(table + "\n")
    print(table)

    # ---------------- final scores of the fixed-eps runs ----------------
    print()
    for r in ["fix_sogclr", "fix_sogclr_gamma1", "sogclr_adamw", "sogclr_gamma1"]:
        fp = os.path.join(a.out_root, r, "final_metrics.json")
        if os.path.exists(fp):
            m = json.load(open(fp))
            print(f"[final] {r:<18} I2T {m['txt_r1']:.2f}  T2I {m['img_r1']:.2f}  ZS {m['zeroshot_top1']:.2f}  "
                  f"score {m['score']:.2f}  (ep {m['epoch'] + 1}, {m['source']})")
        elif os.path.isdir(os.path.join(a.out_root, r)):
            ev = load(os.path.join(a.out_root, r, "eval_log.jsonl"))
            if len(ev):
                b = ev.loc[ev["score"].idxmax()]
                print(f"[running] {r:<18} best partial score so far {b['score']:.2f} at epoch {int(b['epoch']) + 1}")

    # ---------------- figure ----------------
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    k = 0
    for r in ["diag_sogclr", "diag_sogclr_tau003", "fix_sogclr"]:
        if r in per_epoch and "diag_fac_mean" in per_epoch[r]:
            g = per_epoch[r]
            key = "diag_fac_used_mean" if r.startswith("fix_") else "diag_fac_mean"
            axs[0].plot(g.index + 1, g[key], color=PALETTE[k], marker="o", markersize=3, label=LABEL[r])
            axs[1].plot(g.index + 1, g["diag_frac_fac_lt_0.5"] if not r.startswith("fix_") else 0 * g.index,
                        color=PALETTE[k], marker="o", markersize=3, label=LABEL[r])
            k += 1
    axs[0].set_title("Mean weight factor s/(s+eps) actually applied"); axs[0].set_xlabel("epoch"); axs[0].set_ylim(-0.02, 1.05)
    axs[1].set_title("Share of samples with weights shrunk > 2x"); axs[1].set_xlabel("epoch"); axs[1].set_ylim(-0.02, 1.02)
    axs[0].legend(loc="lower left")
    if "diag_isogclr_rho8" in per_epoch and "diag_frac_tw_pos" in per_epoch["diag_isogclr_rho8"]:
        g = per_epoch["diag_isogclr_rho8"]
        axs[2].plot(g.index + 1, g["diag_frac_tw_pos"], color=PALETTE[2], marker="o", markersize=3,
                    label="share with estimated rho-KL > 0")
        axs[2].plot(g.index + 1, g["diag_kl_est_median"] / 11.51, color=PALETTE[3], marker="s", markersize=3,
                    label="median estimated KL / log(n-1)")
        axs[2].set_ylim(-0.02, 1.05); axs[2].legend(loc="lower right")
    axs[2].set_title("iSogCLR rho=8: temperature gradient"); axs[2].set_xlabel("epoch")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(a.results, "figures", f"fig11_eps_diagnostic.{ext}"), bbox_inches="tight")
    print("\n[diag] wrote results/diag/ and results/figures/fig11_eps_diagnostic.png")


if __name__ == "__main__":
    main()
