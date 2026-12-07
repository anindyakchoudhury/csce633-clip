"""
=====================================================================================
 Collect every run in OUT_ROOT -> tables, figures, summary and the submission model.
=====================================================================================
    python analysis/analyze.py --out_root output --results results

Safe to run at ANY time (also while runs are still training): unfinished runs are
shown with their best partial-validation numbers and marked "running".
Called automatically at the end of every Slurm array task.

Outputs (all small, download the whole results/ folder):
  results/summary.md                 one-page overview: best run, gains, status, figure list
  results/tables/*.csv|.md|.tex      all runs, loss/optimizer/ablation/EMA/seed tables
  results/figures/*.png|.pdf         convergence curves, bars, temperatures, speed
  results/raw_logs/<run>/            copies of every run's json/jsonl logs (for re-plotting)
  results/submission/best_model.pth  checkpoint of the best run (by FULL validation score)
"""
import argparse
import fcntl
import json
import math
import os
import shutil
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
from grid import EXPERIMENTS, SEED_GROUPS  # noqa: E402

# -------------------------------------------------------------------------------------
# Plot style: validated categorical palette (fixed order), thin marks, recessive grid
# -------------------------------------------------------------------------------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 8,
})

META = {e["name"]: e for e in EXPERIMENTS}
ORDER = [e["name"] for e in EXPERIMENTS]
LOSS_NAME = {"clip": "CLIP", "sogclr": "SogCLR", "isogclr_new": "iSogCLR", "siglip": "SigLIP"}
OPT_NAME = {"adamw": "AdamW", "rmsprop": "RMSProp", "sgd": "SGD-Nesterov"}


# =====================================================================================
# Loading
# =====================================================================================
def load_jsonl(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line being written right now
    return pd.DataFrame(rows)


def load_run(run_dir):
    name = os.path.basename(run_dir)
    r = {"name": name, "dir": run_dir}
    try:
        r["args"] = json.load(open(os.path.join(run_dir, "args.json")))
    except Exception:
        r["args"] = {}
    r["evals"] = load_jsonl(os.path.join(run_dir, "eval_log.jsonl"))
    r["train"] = load_jsonl(os.path.join(run_dir, "train_log.jsonl"))
    r["iters"] = load_jsonl(os.path.join(run_dir, "iter_log.jsonl"))
    # after a resume the interrupted epoch is trained again -> keep the LAST record of each epoch/step
    if len(r["evals"]):
        r["evals"] = r["evals"].drop_duplicates(["epoch", "model"], keep="last").reset_index(drop=True)
    if len(r["train"]):
        r["train"] = r["train"].drop_duplicates(["epoch"], keep="last").reset_index(drop=True)
    if len(r["iters"]):
        r["iters"] = r["iters"].drop_duplicates(["global_step"], keep="last").reset_index(drop=True)
    fp = os.path.join(run_dir, "final_metrics.json")
    r["final"] = json.load(open(fp)) if os.path.exists(fp) else None
    ip = os.path.join(run_dir, "run_info.json")
    r["info"] = json.load(open(ip)) if os.path.exists(ip) else {}
    tp = os.path.join(run_dir, "tau_final.npz")
    r["tau"] = tp if os.path.exists(tp) else None
    r["status"] = "done" if r["final"] else ("running" if len(r["train"]) or len(r["iters"]) else "pending")
    return r


def opt_key(args):
    o = str(args.get("opt", "")).lower()
    return {"adamw": "adamw", "rmsprop": "rmsprop", "sgd": "sgd", "nesterov": "sgd"}.get(o, o)


def summary_row(r):
    """One row of the master table. Final (full-val) numbers if done, else best partial."""
    a, m = r["args"], META.get(r["name"], {})
    loss = LOSS_NAME.get(a.get("ita_type"), a.get("ita_type"))
    if a.get("sogclr_surrogate"):
        loss = "SogCLR-SQH"                                   # squared-hinge variant
    if a.get("ita_type") == "clip" and not a.get("learnable_temp"):
        loss = "CLIP (fixed tau)"
    row = {"run": r["name"], "tier": m.get("tier"), "description": m.get("desc", ""),
           "loss": loss, "optimizer": OPT_NAME.get(opt_key(a), a.get("opt")),
           "status": r["status"], "epochs_done": int(r["train"]["epoch"].max() + 1) if len(r["train"]) else 0}
    if r["final"]:
        f = r["final"]
        row.update({"I2T_R1": f["txt_r1"], "T2I_R1": f["img_r1"], "ZS_top1": f["zeroshot_top1"], "score": f["score"],
                    "selected": f"ep{f['epoch'] + 1}-{f['source']}", "val": "full",
                    "train_hours": f.get("train_hours"), "gpu": f.get("gpu")})
    elif len(r["evals"]):
        b = r["evals"].loc[r["evals"]["score"].idxmax()]
        row.update({"I2T_R1": b["txt_r1"], "T2I_R1": b["img_r1"], "ZS_top1": b["zeroshot_top1"], "score": b["score"],
                    "selected": f"ep{int(b['epoch']) + 1}-{b['model']}", "val": "partial",
                    "train_hours": float(r["train"]["elapsed_h"].max()) if len(r["train"]) else None,
                    "gpu": r["info"].get("gpu")})
    if len(r["evals"]):
        for src in ["raw", "ema"]:
            e = r["evals"][r["evals"]["model"] == src]
            row[f"best_partial_{src}"] = e["score"].max() if len(e) else np.nan
    return row


# =====================================================================================
# Table writers (no extra dependencies: plain Markdown and LaTeX)
# =====================================================================================
def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def write_table(df, path_base, title=""):
    df.to_csv(path_base + ".csv", index=False)
    cols = list(df.columns)
    with open(path_base + ".md", "w") as f:
        if title:
            f.write(f"**{title}**\n\n")
        f.write("| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n")
        for _, row in df.iterrows():
            f.write("| " + " | ".join(fmt(row[c]) for c in cols) + " |\n")
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    with open(path_base + ".tex", "w") as f:
        f.write("% auto-generated by analysis/analyze.py\n\\begin{table}[t]\n\\centering\\small\n")
        f.write("\\begin{tabular}{" + "l" * len(cols) + "}\n\\toprule\n")
        f.write(" & ".join(esc(c) for c in cols) + " \\\\\n\\midrule\n")
        for _, row in df.iterrows():
            f.write(" & ".join(esc(fmt(row[c])) for c in cols) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        if title:
            f.write(f"\\caption{{{esc(title)}}}\n")
        f.write("\\end{table}\n")


# =====================================================================================
# Figure helpers
# =====================================================================================
def save(fig, figdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(figdir, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def short(name):
    m = META.get(name)
    return name if m is None else name.replace("_", " ")


def curve_plot(ax, runs, names, metric="score", src="raw", xkey="epoch", label_fn=short, colors=None):
    """Validation curve per run (one line per run, fixed palette order)."""
    plotted = 0
    for i, n in enumerate(names):
        r = runs.get(n)
        if r is None or not len(r["evals"]):
            continue
        e = r["evals"][r["evals"]["model"] == src].sort_values("epoch")
        if not len(e):
            continue
        x = e[xkey] + 1 if xkey == "epoch" else e[xkey]
        c = (colors or PALETTE)[i % len(PALETTE)]
        ax.plot(x, e[metric], color=c, label=label_fn(n), marker="o", markersize=3.5)
        plotted += 1
    if xkey == "epoch":
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    return plotted


# =====================================================================================
# main analysis
# =====================================================================================
@contextmanager
def locked(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)      # several Slurm tasks may finish at the same time
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def analyze(out_root, res):
    figdir, tabdir = os.path.join(res, "figures"), os.path.join(res, "tables")
    for d in [figdir, tabdir, os.path.join(res, "raw_logs"), os.path.join(res, "submission")]:
        os.makedirs(d, exist_ok=True)

    # ---------------- load every run folder (grid order first, then anything else) ----------------
    dirs = [d for d in sorted(os.listdir(out_root)) if not d.startswith(("_", "diag_")) and os.path.isdir(os.path.join(out_root, d))] \
        if os.path.isdir(out_root) else []
    dirs = sorted(dirs, key=lambda n: ORDER.index(n) if n in ORDER else 999)
    runs = {d: load_run(os.path.join(out_root, d)) for d in dirs}
    print(f"[analyze] {len(runs)} run folders found in {out_root}")

    # ---------------- copy small logs (for re-plotting offline) ----------------
    for n, r in runs.items():
        dst = os.path.join(res, "raw_logs", n)
        os.makedirs(dst, exist_ok=True)
        for fn in ["args.json", "run_info.json", "final_metrics.json", "eval_log.jsonl", "train_log.jsonl",
                   "iter_log.jsonl", "tau_final.npz"]:
            src = os.path.join(r["dir"], fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dst, fn))

    # ---------------- master table ----------------
    rows = [summary_row(r) for r in runs.values()]
    for e in EXPERIMENTS:                   # list not-yet-started runs too
        if e["name"] not in runs and not e["name"].startswith("diag_"):
            rows.append({"run": e["name"], "tier": e["tier"], "description": e["desc"], "status": "pending"})
    master = pd.DataFrame(rows)
    cols = ["run", "tier", "loss", "optimizer", "status", "epochs_done", "I2T_R1", "T2I_R1", "ZS_top1", "score",
            "val", "selected", "best_partial_raw", "best_partial_ema", "train_hours", "gpu", "description"]
    for c in cols:                          # runs without results yet -> keep every column (as NaN)
        if c not in master.columns:
            master[c] = np.nan
    master = master[cols]
    write_table(master, os.path.join(tabdir, "all_runs"), "All runs (score = mean of I2T R@1, T2I R@1, ZS top-1; %)")

    done = {n: r for n, r in runs.items() if r["status"] == "done"}
    scored = master.dropna(subset=["score"])
    base = scored[scored["run"] == "sogclr_adamw"]["score"]
    base_score = float(base.iloc[0]) if len(base) else None

    # ---------------- table: loss comparison (AdamW) ----------------
    loss_runs = [e["name"] for e in EXPERIMENTS if "loss" in e["tags"] or "loss_extra" in e["tags"]]
    t = scored[scored["run"].isin(loss_runs)][["run", "loss", "I2T_R1", "T2I_R1", "ZS_top1", "score", "val"]]
    if len(t):
        write_table(t, os.path.join(tabdir, "loss_comparison"), "Loss functions (AdamW)")

    # ---------------- table: optimizer x loss matrix ----------------
    opt_runs = scored[scored["run"].isin([e["name"] for e in EXPERIMENTS if any(x.startswith("opt_") for x in e["tags"])])]
    if len(opt_runs):
        mat = opt_runs.pivot_table(index="loss", columns="optimizer", values="score", aggfunc="first").reset_index()
        write_table(mat, os.path.join(tabdir, "optimizer_by_loss"), "Score by loss (rows) and optimizer (columns)")

    # ---------------- table: ablations vs baseline ----------------
    abl = [e["name"] for e in EXPERIMENTS if "ablation" in e["tags"]]
    t = scored[scored["run"].isin(abl)][["run", "I2T_R1", "T2I_R1", "ZS_top1", "score", "val", "description"]].copy()
    if len(t) and base_score is not None:
        t.insert(5, "delta_vs_baseline", t["score"] - base_score)
    if len(t):
        write_table(t, os.path.join(tabdir, "ablations"), "Ablations relative to the SogCLR+AdamW baseline")

    # ---------------- table: EMA vs raw ----------------
    if "best_partial_raw" in master:
        t = master.dropna(subset=["best_partial_raw"])[["run", "best_partial_raw", "best_partial_ema"]].copy()
        t["ema_gain"] = t["best_partial_ema"] - t["best_partial_raw"]
        write_table(t, os.path.join(tabdir, "ema_vs_raw"), "Best partial-validation score: raw vs EMA weights")

    # ---------------- table: seeds (mean +- std) ----------------
    srows = []
    for g, names in SEED_GROUPS.items():
        vals = [done[n]["final"]["score"] for n in names if n in done]
        if vals:
            srows.append({"method": g, "n_seeds": len(vals), "mean_score": float(np.mean(vals)),
                          "std_score": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan})
    if srows:
        write_table(pd.DataFrame(srows), os.path.join(tabdir, "seeds"), "Seed variance (full validation score)")

    figs = []   # (file, caption)

    # ---------------- Fig 1: loss comparison curves (4 panels: score + 3 components) ----------------
    names = [n for n in ["clip_adamw", "sogclr_adamw", "isogclr_adamw", "siglip_adamw"] if n in runs]
    if names:
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.1), sharex=True)
        for ax, (mkey, title) in zip(axs, [("score", "Project score"), ("txt_r1", "I2T R@1 (COCO)"),
                                           ("img_r1", "T2I R@1 (COCO)"), ("zeroshot_top1", "ZS top-1 (ImageNet subset)")]):
            curve_plot(ax, runs, names, mkey)
            ax.set_title(title); ax.set_xlabel("epoch")
        axs[0].set_ylabel("%"); axs[0].legend(loc="lower right")
        save(fig, figdir, "fig1_loss_comparison_curves")
        figs.append(("fig1_loss_comparison_curves", "Validation curves of the four loss functions (AdamW, raw weights)."))

    # ---------------- Fig 2: optimizer comparison, one panel per loss ----------------
    panels = [("CLIP", ["clip_adamw", "clip_rmsprop"]), ("SogCLR", ["sogclr_adamw", "sogclr_rmsprop", "sogclr_sgd"]),
              ("iSogCLR", ["isogclr_adamw", "isogclr_rmsprop"])]
    if any(n in runs for _, ns in panels for n in ns):
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True)
        for ax, (title, ns) in zip(axs, panels):
            # colour follows the optimizer (AdamW / RMSProp / SGD) in every panel
            col = {"adamw": PALETTE[0], "rmsprop": PALETTE[1], "sgd": PALETTE[2]}
            for n in ns:
                r = runs.get(n)
                if r is None or not len(r["evals"]):
                    continue
                e = r["evals"][r["evals"]["model"] == "raw"].sort_values("epoch")
                ok = opt_key(r["args"])
                ax.plot(e["epoch"] + 1, e["score"], color=col.get(ok, PALETTE[3]), marker="o", markersize=3.5,
                        label=OPT_NAME.get(ok, ok))
            ax.set_title(f"{title} loss"); ax.set_xlabel("epoch")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="best")           # matplotlib picks the emptiest corner
        axs[0].set_ylabel("project score (%)")
        save(fig, figdir, "fig2_optimizer_comparison")
        figs.append(("fig2_optimizer_comparison", "Optimizer comparison for each loss (validation score vs epoch)."))

    # ---------------- Fig 3: training loss curves (one panel per loss: scales differ) ----------------
    groups = {}
    for n, r in runs.items():
        if len(r["iters"]) and n in META and META[n]["tier"] == 1:
            groups.setdefault(r["args"].get("ita_type"), []).append(n)
    if groups:
        fig, axs = plt.subplots(1, len(groups), figsize=(3.3 * len(groups), 3.0), squeeze=False)
        for ax, (ita, ns) in zip(axs[0], groups.items()):
            for i, n in enumerate(ns):
                it = runs[n]["iters"].sort_values("global_step")
                y = it["loss"].rolling(10, min_periods=1).mean()          # light smoothing
                ax.plot(it["global_step"], y, color=PALETTE[i], linewidth=1.5,
                        label=OPT_NAME.get(opt_key(runs[n]["args"]), n))
            ax.set_title(f"{LOSS_NAME.get(ita, ita)} training loss"); ax.set_xlabel("iteration")
            ax.legend(loc="upper right")
        save(fig, figdir, "fig3_training_loss")
        figs.append(("fig3_training_loss", "Training loss (smoothed) per loss function; colours = optimizer."))

    # ---------------- Fig 4: ablations as change vs the baseline (bars start at 0 = baseline) ----------------
    t = scored[scored["run"].isin(abl) & (scored["run"] != "sogclr_adamw")].copy()
    if len(t) and base_score is not None:
        t["delta"] = t["score"] - base_score
        t = t.sort_values("delta")
        fig, ax = plt.subplots(figsize=(7, 0.42 * len(t) + 1.2))
        colors = [PALETTE[0] if d >= 0 else PALETTE[1] for d in t["delta"]]
        ax.barh(t["run"], t["delta"], color=colors, height=0.6)
        span = max(t["delta"].abs().max(), 0.1)
        for y, (d, sc, v) in enumerate(zip(t["delta"], t["score"], t["val"])):
            ax.text(d + (0.02 * span if d >= 0 else -0.02 * span), y,
                    f"{d:+.2f} ({sc:.2f}{'' if v == 'full' else '*'})", va="center",
                    ha="left" if d >= 0 else "right", fontsize=8, color=TEXT)
        ax.axvline(0, color="#666666", linewidth=1)
        ax.set_xlim(min(0.0, t["delta"].min()) - 0.45 * span, max(0.0, t["delta"].max()) + 0.6 * span)
        unfinished = (t["val"] != "full").any()
        ax.set_xlabel(f"change in project score vs baseline SogCLR+AdamW ({base_score:.2f}), points\n"
                      "label: delta (absolute score)" + ("; * = not finished" if unfinished else ""))
        ax.grid(axis="y", visible=False)
        save(fig, figdir, "fig4_ablations")
        figs.append(("fig4_ablations", "Change of the validation score of each variant relative to the SogCLR baseline."))

    # ---------------- Fig 5: gamma (moving-average) study ----------------
    names = [n for n in ["sogclr_adamw", "sogclr_gamma1", "sogclr_gammacos", "proposed_sogclr"] if n in runs]
    if len(names) >= 2:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        lab = {"sogclr_adamw": "gamma = 0.8 (official)", "sogclr_gamma1": "gamma = 1 (no moving average)",
               "sogclr_gammacos": "gamma cosine 1 -> 0.2", "proposed_sogclr": "gamma cosine + head LR x10"}
        curve_plot(ax, runs, names, "score", label_fn=lambda n: lab.get(n, n))
        ax.set_xlabel("epoch"); ax.set_ylabel("project score (%)"); ax.legend(loc="lower right")
        ax.set_title("Effect of the moving-average parameter gamma (SogCLR)")
        save(fig, figdir, "fig5_gamma_study")
        figs.append(("fig5_gamma_study", "SogCLR with different moving-average parameters gamma."))

    # ---------------- Fig 6: score vs wall-clock time (speed of convergence) ----------------
    names = [n for n in ["clip_adamw", "sogclr_adamw", "isogclr_adamw", "siglip_adamw", "proposed_sogclr",
                         "proposed_isogclr"] if n in runs]
    if names:
        fig, ax = plt.subplots(figsize=(5.5, 3.3))
        curve_plot(ax, runs, names, "score", xkey="elapsed_h")
        ax.set_xlabel("wall-clock hours (training + evaluation)"); ax.set_ylabel("project score (%)")
        ax.legend(loc="lower right"); ax.set_title("Convergence vs. time")
        save(fig, figdir, "fig6_score_vs_time")
        figs.append(("fig6_score_vs_time", "Validation score against wall-clock time."))

    # ---------------- Fig 7: learned per-sample temperatures (iSogCLR) ----------------
    tau_runs = [n for n, r in runs.items() if r["tau"]]
    if tau_runs:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
        data = {n: np.load(runs[n]["tau"]) for n in tau_runs[:3]}     # <= 3 series (validated all-pairs set)
        for key in ["tau_image", "tau_text"]:
            allv = np.concatenate([d[key] for d in data.values()])
            data_bins = np.linspace(allv.min(), allv.max() + 1e-6, 61)   # SAME bins for every run
            for i, (n, d) in enumerate(data.items()):
                ax = axs[0] if key == "tau_image" else axs[1]
                ax.hist(d[key], bins=data_bins, color=PALETTE[i], alpha=0.55, label=short(n))
        for ax, title in [(axs[0], "image temperatures"), (axs[1], "text temperatures")]:
            ax.set_title(f"Learned {title}"); ax.set_xlabel("tau")
        axs[0].set_ylabel("# training samples"); axs[0].legend()
        save(fig, figdir, "fig7_isogclr_temperatures")
        figs.append(("fig7_isogclr_temperatures", "Distribution of learned individual temperatures (iSogCLR)."))

    # ---------------- Fig 8: gain from weight averaging (EMA - raw), bars start at 0 ----------------
    if "best_partial_raw" in master:
        t = master.dropna(subset=["best_partial_raw", "best_partial_ema"]).copy()
        if len(t):
            t["gain"] = t["best_partial_ema"] - t["best_partial_raw"]
            fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(t) + 2), 3.2))
            x = np.arange(len(t))
            ax.bar(x, t["gain"], 0.6, color=[PALETTE[0] if g >= 0 else PALETTE[1] for g in t["gain"]])
            ax.axhline(0, color="#666666", linewidth=1)
            ax.set_xticks(x); ax.set_xticklabels(t["run"], rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("EMA - raw (score points)")
            ax.set_title("Gain from averaging the weights (best partial-val score)")
            ax.grid(axis="x", visible=False)
            save(fig, figdir, "fig8_ema_vs_raw")
            figs.append(("fig8_ema_vs_raw", "Score gain of the EMA (weight-averaged) model over the raw weights, per run."))

    # ---------------- Fig 9: metric components of the finished runs ----------------
    t = scored[scored["val"] == "full"].sort_values("score", ascending=False).head(10) if len(scored) else scored
    if len(t):
        fig, ax = plt.subplots(figsize=(max(6, 0.75 * len(t) + 2), 3.3))
        x = np.arange(len(t)); w = 0.27
        for j, (k, lab) in enumerate([("I2T_R1", "I2T R@1"), ("T2I_R1", "T2I R@1"), ("ZS_top1", "ZS top-1")]):
            ax.bar(x + (j - 1) * (w + 0.01), t[k], w, color=PALETTE[j], label=lab)
        ax.set_xticks(x); ax.set_xticklabels(t["run"], rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("%"); ax.grid(axis="x", visible=False)
        ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
        ax.set_title("Top runs: components of the project metric (full validation)", pad=22)
        save(fig, figdir, "fig9_metric_components")
        figs.append(("fig9_metric_components", "I2T R@1, T2I R@1 and zero-shot top-1 of the best runs."))

    # ---------------- Fig 10: temperature trajectories during training ----------------
    names = [n for n in ["clip_adamw", "siglip_adamw", "isogclr_adamw", "isogclr_rho3"] if n in runs and len(runs[n]["iters"])]
    if names:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        for i, n in enumerate(names):
            it = runs[n]["iters"].sort_values("global_step")
            ax.plot(it["global_step"], it["tau_img"], color=PALETTE[i], label=short(n), linewidth=1.5)
        ax.set_xlabel("iteration"); ax.set_ylabel("average temperature tau"); ax.set_yscale("log")
        ax.legend(); ax.set_title("Temperature during training")
        save(fig, figdir, "fig10_temperature_trajectory")
        figs.append(("fig10_temperature_trajectory", "Average (learned) temperature during training."))

    # ---------------- submission: best finished run by FULL validation score ----------------
    best_line = "No finished run yet."
    if done:
        bn = max(done, key=lambda n: done[n]["final"]["score"])
        bf = done[bn]["final"]
        src = os.path.join(done[bn]["dir"], "checkpoint_best.pth")
        dst = os.path.join(res, "submission", "best_model.pth")
        info_p = os.path.join(res, "submission", "model_info.json")
        prev = json.load(open(info_p)).get("run") if os.path.exists(info_p) else None
        if os.path.exists(src) and (prev != bn or not os.path.exists(dst)):
            shutil.copy2(src, dst)
        json.dump({"run": bn, "description": META.get(bn, {}).get("desc"), "metrics_full_val": {
            k: bf[k] for k in ["txt_r1", "img_r1", "zeroshot_top1", "score", "txt_r5", "img_r5", "txt_r10", "img_r10"]},
            "selected_epoch": bf["epoch"] + 1, "weights": bf["source"], "args": done[bn]["args"]},
            open(info_p, "w"), indent=2)
        a = done[bn]["args"]
        with open(os.path.join(res, "submission", "EVAL_COMMAND.txt"), "w") as f:
            f.write("# Official-style evaluation of the submitted checkpoint (same flags as the course eval.slurm)\n"
                    "python bimodal_exps/clip.py --data_path <DATA>/datasets --ann_path <DATA>/clip_train "
                    "--init_model --ita_type sogclr --evaluate --checkpoint results/submission/best_model.pth "
                    "--zs_dataset imagenet --zs_datafolder <DATA>/datasets/imagenet/val --output_dir output/_eval_submission\n"
                    f"# architecture: image_encoder={a.get('image_encoder')} text_encoder={a.get('text_encoder')} "
                    f"embed_dim={a.get('embed_dim')} image_res={a.get('image_res')}\n")
        gain = f" ({bf['score'] - base_score:+.2f} points vs baseline {base_score:.2f})" if base_score is not None else ""
        best_line = (f"**Best run: `{bn}`** - {META.get(bn, {}).get('desc', '')}\n\n"
                     f"Full validation: I2T R@1 **{bf['txt_r1']:.2f}**, T2I R@1 **{bf['img_r1']:.2f}**, "
                     f"ZS top-1 **{bf['zeroshot_top1']:.2f}** -> score **{bf['score']:.2f}**{gain}. "
                     f"Selected: epoch {bf['epoch'] + 1}, {bf['source']} weights.")

    # ---------------- summary.md ----------------
    n_done = sum(r["status"] == "done" for r in runs.values())
    n_run = sum(r["status"] == "running" for r in runs.values())
    with open(os.path.join(res, "summary.md"), "w") as f:
        f.write("# CSCE 633 CLIP project - results summary (auto-generated)\n\n")
        f.write(f"Runs: **{n_done} finished**, {n_run} running, {len([e for e in EXPERIMENTS if not e['name'].startswith('diag_')]) - n_done - n_run} pending "
                f"(of {len([e for e in EXPERIMENTS if not e['name'].startswith('diag_')])} in the grid).\n\n")
        f.write("Score = mean(I2T R@1, T2I R@1, ImageNet zero-shot top-1) on the validation sets, in %. "
                "'full' = final fp32 evaluation on the full validation sets; 'partial' = in-training evaluation "
                "(ImageNet subset), for unfinished runs.\n\n")
        f.write(best_line + "\n\n## Ranking\n\n")
        if len(scored):
            rk = scored.sort_values("score", ascending=False)[["run", "status", "I2T_R1", "T2I_R1", "ZS_top1", "score", "val", "selected"]]
            f.write("| " + " | ".join(rk.columns) + " |\n|" + "|".join(["---"] * len(rk.columns)) + "|\n")
            for _, row in rk.iterrows():
                f.write("| " + " | ".join(fmt(row[c]) for c in rk.columns) + " |\n")
        f.write("\n## Figures\n\n")
        for fn, cap in figs:
            f.write(f"- `figures/{fn}.png` - {cap}\n")
        f.write("\n## Tables\n\nSee `tables/` (.csv for data, .md to read, .tex to paste into the LaTeX report).\n")
    print(f"[analyze] {n_done} finished / {n_run} running. Summary: {os.path.join(res, 'summary.md')}")
    print(best_line.replace("**", ""))


def main():
    ap = argparse.ArgumentParser()
    proj = os.path.dirname(HERE)
    ap.add_argument("--out_root", default=os.environ.get("OUT_ROOT", os.path.join(proj, "output")))
    ap.add_argument("--results", default=os.environ.get("RESULTS_DIR", os.path.join(proj, "results")))
    a = ap.parse_args()
    with locked(os.path.join(a.results, ".analyze.lock")):
        analyze(a.out_root, a.results)


if __name__ == "__main__":
    main()
