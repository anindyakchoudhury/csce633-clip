"""
=====================================================================================
 Experiment grid: EVERY training run of the project is defined here (single source
 of truth). The Slurm array job, the smoke test and the analysis script all read it.
=====================================================================================
Usage
  python experiments/grid.py list                       # table of all runs
  python experiments/grid.py count --tiers 1,2,3        # number of runs (Slurm array size)
  python experiments/grid.py cmd   --index 0            # print the training command of run 0
  python experiments/grid.py run   --index 0            # run it (used by the Slurm array)
  python experiments/grid.py smoke                      # quick GPU test of every code path

Fixed by the project rules (never changed here): ResNet-50 + DistilBERT, CC3M-100k,
batch size 128, 30 epochs, image resolution 256 (official default), embed dim 256.

Tiers = priority order (the Slurm array runs them in this order):
  Tier 1  REQUIRED comparisons: >=3 losses, >=2 optimizers (a 3x2 factorial + extras)
  Tier 2  insight / improvement experiments + our proposed method
  Tier 3  robustness: second seeds + extra variants (cancel these first if short on time)
"""
import argparse
import fcntl
import getpass
import os
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)

# -------------------------------------------------------------------------------------
# Settings shared by every run (official defaults unless noted)
# -------------------------------------------------------------------------------------
COMMON = {
    "epochs": 30, "batch_size_train": 128, "image_res": 256, "embed_dim": 256,   # fixed by project
    "lr": 2e-4, "weight_decay": 0.02, "warmup_epochs": 5, "sched": "cosine",     # official defaults
    "temp": 0.01, "tau_init": 0.01, "sogclr_gamma": 0.8,                         # official defaults
    "eval_every": 3, "zs_eval_max": 5000, "ema_decay": 0.999,                   # [CSCE633]
    "seed": 42,
}
FLAGS_COMMON = ["init_model", "use_amp", "channels_last"]

# Optimizer presets. Class link (lecture 8 "Stochastic Optimization"): SGD with Nesterov
# momentum, RMSProp (moving average of squared gradients), Adam(W).
OPT = {
    "adamw":   {"opt": "adamW", "lr": 2e-4, "weight_decay": 0.02},
    # coupled L2 decay is kept small for the adaptive/SGD methods: with lr-normalised steps a
    # coupled 0.02 L2 term would dominate the tiny contrastive gradients (see README)
    "rmsprop": {"opt": "rmsprop", "lr": 2e-4, "weight_decay": 1e-4},
    "sgd":     {"opt": "sgd", "lr": 1e-2, "momentum": 0.9, "weight_decay": 1e-4, "clip_grad": 5.0},
}

# Loss presets
LOSS = {
    "clip":    {"ita_type": "clip", "learnable_temp": True},           # original CLIP: learnable global tau
    "sogclr":  {"ita_type": "sogclr"},                                 # global contrastive loss, fixed tau
    "isogclr": {"ita_type": "isogclr_new"},                            # individual temperatures (official rho=8)
    "siglip":  {"ita_type": "siglip"},                                 # pairwise logistic loss
}

# Our two improvements (motivated in README / report):
#   gamma schedule : decreasing inner step size of the moving average (1.0 -> 0.2 over 15 epochs)
#   head LR x10    : new (random) projection layers learn faster than the pretrained encoders
#   rho = 3        : makes the iSogCLR DRO constraint active for B=128 (rho < log(127) = 4.84)
GAMMA_COS = {"sogclr_gamma": 1.0, "gamma_schedule": "cosine", "gamma_min": 0.2, "gamma_decay_epochs": 15}
HEAD10 = {"head_lr_mult": 10.0}
DIAG_SHORT = {"diag": True, "stop_after_epochs": 12, "eval_every": 100, "ckpt_every": 100}
RHO3 = {"rho_I": 3.0, "rho_T": 3.0, "isogclr_tau_lr": 3e-4}


def E(name, tier, tags, desc, *parts):
    """Build one experiment: merge OPT/LOSS/improvement dicts left to right."""
    args = {}
    for p in parts:
        args.update(p)
    return {"name": name, "tier": tier, "tags": tags, "desc": desc, "args": args}


EXPERIMENTS = [
    # ------------------------------ Tier 1: required comparisons ------------------------------
    E("sogclr_adamw", 1, ["loss", "opt_sogclr", "baseline", "ablation", "gamma"],
      "Baseline: official SogCLR (GCL, gamma=0.8, tau=0.01) + AdamW", LOSS["sogclr"], OPT["adamw"]),
    E("clip_adamw", 1, ["loss", "opt_clip"], "CLIP mini-batch loss (learnable tau) + AdamW",
      LOSS["clip"], OPT["adamw"]),
    E("isogclr_adamw", 1, ["loss", "opt_isogclr", "isogclr"], "iSogCLR (official rho=8) + AdamW",
      LOSS["isogclr"], OPT["adamw"]),
    E("siglip_adamw", 1, ["loss"], "SigLIP pairwise logistic loss + AdamW", LOSS["siglip"], OPT["adamw"]),
    E("sogclr_rmsprop", 1, ["opt_sogclr"], "SogCLR + RMSProp", LOSS["sogclr"], OPT["rmsprop"]),
    E("clip_rmsprop", 1, ["opt_clip"], "CLIP + RMSProp", LOSS["clip"], OPT["rmsprop"]),
    E("isogclr_rmsprop", 1, ["opt_isogclr"], "iSogCLR + RMSProp", LOSS["isogclr"], OPT["rmsprop"]),
    E("sogclr_sgd", 1, ["opt_sogclr"], "SogCLR + SGD-Nesterov (lr 0.01, clip 5)", LOSS["sogclr"], OPT["sgd"]),

    # ------------------------------ Tier 2: insight + proposed ------------------------------
    E("sogclr_gamma1", 2, ["gamma", "ablation"], "SogCLR gamma=1 (NO moving average -> mini-batch estimate)",
      LOSS["sogclr"], OPT["adamw"], {"sogclr_gamma": 1.0}),
    E("sogclr_gammacos", 2, ["gamma", "ablation"], "SogCLR gamma cosine 1.0->0.2",
      LOSS["sogclr"], OPT["adamw"], GAMMA_COS),
    E("sogclr_headlr10", 2, ["ablation"], "SogCLR + head LR x10", LOSS["sogclr"], OPT["adamw"], HEAD10),
    E("sogclr_tau003", 2, ["ablation"], "SogCLR tau=0.03 (temperature sensitivity)",
      LOSS["sogclr"], OPT["adamw"], {"temp": 0.03}),
    E("isogclr_rho3", 2, ["isogclr", "ablation"], "iSogCLR rho=3, tau step 3e-4 (active DRO constraint)",
      LOSS["isogclr"], OPT["adamw"], RHO3),
    E("proposed_sogclr", 2, ["proposed", "ablation"], "PROPOSED-A: SogCLR + gamma cosine + head LR x10 (+EMA select)",
      LOSS["sogclr"], OPT["adamw"], GAMMA_COS, HEAD10),
    E("proposed_isogclr", 2, ["proposed", "isogclr", "ablation"],
      "PROPOSED-B: iSogCLR rho=3 + gamma cosine + head LR x10 (+EMA select)",
      LOSS["isogclr"], OPT["adamw"], RHO3, GAMMA_COS, HEAD10),

    # ------------------------------ Tier 3: robustness ------------------------------
    E("proposed_sogclr_s2", 3, ["seed"], "PROPOSED-A, seed 2", LOSS["sogclr"], OPT["adamw"], GAMMA_COS, HEAD10,
      {"seed": 2}),
    E("proposed_isogclr_s2", 3, ["seed"], "PROPOSED-B, seed 2", LOSS["isogclr"], OPT["adamw"], RHO3, GAMMA_COS,
      HEAD10, {"seed": 2}),
    E("sogclr_adamw_s2", 3, ["seed"], "Baseline, seed 2", LOSS["sogclr"], OPT["adamw"], {"seed": 2}),
    E("sogclr_sqh", 3, ["loss_extra"], "SogCLR with squared-hinge surrogate (SVM-style), c=1",
      LOSS["sogclr"], OPT["adamw"], {"sogclr_surrogate": True, "surrogate_c": 1.0}),
    E("clip_adamw_fixedtau", 3, ["loss_extra"], "CLIP loss with FIXED tau=0.01", {"ita_type": "clip"}, OPT["adamw"]),

    # ------------------------------ Tier 4: epsilon diagnostics (added after the review) ------------------------------
    # The official SogCLR adds eps=1e-8 AFTER the log-sum-exp rescaling by the running max b_i, so in the
    # original scale it acts like eps*e^{b_i}. These runs measure how often that shrinks the weights.
    E("diag_sogclr", 4, ["diag"], "DIAG: baseline SogCLR, 12 epochs, logs eps suppression",
      LOSS["sogclr"], OPT["adamw"], DIAG_SHORT),
    E("diag_sogclr_tau003", 4, ["diag"], "DIAG: SogCLR tau=0.03, 12 epochs", LOSS["sogclr"], OPT["adamw"],
      {"temp": 0.03}, DIAG_SHORT),
    E("diag_isogclr_rho8", 4, ["diag"], "DIAG: iSogCLR rho=8, 12 epochs, logs clamp + sign of tau gradient",
      LOSS["isogclr"], OPT["adamw"], DIAG_SHORT),
    E("fix_sogclr", 4, ["epsfix"], "SogCLR baseline with eps applied in the original scale (full 30 epochs)",
      LOSS["sogclr"], OPT["adamw"], {"sogclr_eps_mode": "fixed", "diag": True}),
    E("fix_sogclr_gamma1", 4, ["epsfix"], "Fixed-eps SogCLR with gamma=1 (no moving average)",
      LOSS["sogclr"], OPT["adamw"], {"sogclr_eps_mode": "fixed", "sogclr_gamma": 1.0, "diag": True}),
]

# Seed pairs for mean +- std in the analysis
SEED_GROUPS = {
    "Baseline (SogCLR+AdamW)": ["sogclr_adamw", "sogclr_adamw_s2"],
    "Proposed-A (SogCLR)": ["proposed_sogclr", "proposed_sogclr_s2"],
    "Proposed-B (iSogCLR)": ["proposed_isogclr", "proposed_isogclr_s2"],
}

# Short labels used in plots / tables
LABELS = {e["name"]: e["desc"] for e in EXPERIMENTS}


def selected(tiers):
    t = {int(x) for x in str(tiers).replace("+", ",").replace(" ", ",").split(",") if x.strip()}
    return [e for e in EXPERIMENTS if e["tier"] in t]


def to_cli(d):
    """dict -> list of CLI tokens (booleans become flags)."""
    out = []
    for k, v in d.items():
        if isinstance(v, bool):
            if v:
                out.append(f"--{k}")
        else:
            out += [f"--{k}", str(v)]
    return out


def build_cmd(exp, data_root, out_root, num_workers=8, extra=""):
    args = dict(COMMON)
    args.update(exp["args"])
    cmd = [sys.executable, os.path.join(PROJECT_DIR, "bimodal_exps", "clip.py"),
           "--data_path", os.path.join(data_root, "datasets"),
           "--ann_path", os.path.join(data_root, "clip_train"),
           "--train_file", "cc3m_train_subset.json",
           "--train_image_root", "cc3m_subset_100k",
           "--zs_dataset", "imagenet",
           "--zs_datafolder", os.path.join(data_root, "datasets", "imagenet", "val"),
           "--output_dir", os.path.join(out_root, exp["name"]),
           "--num_workers", str(num_workers)]
    cmd += [f"--{f}" for f in FLAGS_COMMON]
    cmd += to_cli(args)
    if extra:
        cmd += shlex.split(extra)   # later flags override earlier ones (argparse keeps the last)
    return cmd


# Smoke test: one short run per distinct code path, at the REAL batch size / resolution
SMOKE_NAMES = ["proposed_sogclr", "clip_rmsprop", "proposed_isogclr", "siglip_adamw", "sogclr_sgd", "sogclr_sqh"]
SMOKE_EXTRA = ("--epochs 2 --max_iters_per_epoch 30 --eval_every 1 --zs_eval_max 1000 --zs_final_max 2000 "
               "--coco_eval_max 500 --coco_final_max 1000 --warmup_epochs 1 --log_every 10 --force --no_resume")


# =====================================================================================
# [CSCE633] Optional: copy the dataset to the GPU node's LOCAL disk before training.
#   /mnt/shared-scratch is network storage; reading ~100k small JPEGs per epoch from it can
#   leave the GPU waiting. Enabled when the file  <project>/STAGE_LOCAL  exists (create it
#   with `touch STAGE_LOCAL`; tasks that start afterwards use it) or env STAGE_LOCAL=1.
#   * done ONCE per node (file lock: 4 tasks on one node share one copy)
#   * extracts the archives in data/downloads/ (big sequential reads = fast on network storage)
#   * skips RAM-backed /tmp (tmpfs) and disks with < 25 GB free; any failure -> network data
# =====================================================================================
EXPECTED = ["clip_train/cc3m_train_subset.json", "clip_train/coco_val.json", "datasets/cc3m_subset_100k",
            "datasets/mscoco_val/mscoco_val2014_subset_5k", "datasets/imagenet/val"]
ARCHIVES = [("clip_train.tar.gz", ""), ("cc3m_subset_100k.tar.gz", "datasets"),
            ("mscoco_val.tar.gz", "datasets"), ("val.tar", "datasets/imagenet")]


def _fs_type(path):
    best, typ = "", "unknown"
    try:
        for line in open("/proc/mounts"):
            mnt, t = line.split()[1], line.split()[2]
            if (path == mnt or path.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best):
                best, typ = mnt, t
    except Exception:
        pass
    return typ


def _n_entries(path):
    return len(os.listdir(path)) if os.path.isdir(path) else (1 if os.path.isfile(path) else -1)


def _stage(net_root, local):
    t0 = time.time()
    dl = os.path.join(net_root, "downloads")
    if all(os.path.exists(os.path.join(dl, a)) for a, _ in ARCHIVES):
        for a, sub in ARCHIVES:
            dest = os.path.join(local, sub)
            os.makedirs(dest, exist_ok=True)
            print(f"[stage] extracting {a} -> {dest}", flush=True)
            subprocess.run(["tar", "-xf", os.path.join(dl, a), "-C", dest], check=True)
    # anything missing (archive with another layout / no archives): copy that path directly
    for rel in EXPECTED:
        dst = os.path.join(local, rel)
        if not os.path.exists(dst):
            src = os.path.realpath(os.path.join(net_root, rel))
            print(f"[stage] copying {src} -> {dst}", flush=True)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)
    # verify: same number of entries as the network copy
    for rel in EXPECTED:
        a, b = _n_entries(os.path.join(net_root, rel)), _n_entries(os.path.join(local, rel))
        if a != b:
            raise RuntimeError(f"verification failed for {rel}: network {a} vs local {b} entries")
    print(f"[stage] local copy ready in {(time.time() - t0) / 60:.1f} min", flush=True)


def stage_data_local(net_root):
    if not (os.environ.get("STAGE_LOCAL") == "1" or os.path.exists(os.path.join(PROJECT_DIR, "STAGE_LOCAL"))):
        return net_root

    try:
        bases = [b for b in ["/tmp", os.environ.get("TMPDIR")] if b and os.path.isdir(b)]
        for base in bases:
            local = os.path.join(base, f"clip633_data_{getpass.getuser()}")
            if os.path.exists(os.path.join(local, ".complete")):
                print(f"[stage] using existing local copy {local}", flush=True)
                return local
            typ, free = _fs_type(base), shutil.disk_usage(base).free / 1e9
            print(f"[stage] candidate {base}: fs={typ}, free={free:.0f} GB", flush=True)
            # RAM-backed /tmp (tmpfs) is fine when it is large (Olympus GPU nodes: ~200 GB free);
            # the ~11 GB copy is then served from RAM = fastest possible. Small tmpfs is skipped.
            need = 60 if typ in ("tmpfs", "ramfs") else 25
            if free < need:
                continue
            with open(local + ".lock", "w") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)          # other tasks on this node wait here
                if not os.path.exists(os.path.join(local, ".complete")):
                    shutil.rmtree(local, ignore_errors=True)
                    os.makedirs(local)
                    _stage(net_root, local)
                    open(os.path.join(local, ".complete"), "w").write(time.ctime())
            return local
        print("[stage] no suitable local disk -> reading from network storage", flush=True)
    except Exception as ex:  # never kill a run because of staging
        print(f"[stage] FAILED ({ex}) -> reading from network storage", flush=True)
    return net_root


def cleanup_local(local, net_root):
    """Delete the node-local copy when no other task of ours is RUNNING on this node
    (frees ~11 GB of the node's RAM disk for other users). Never raises."""
    if local == net_root:
        return
    try:
        node = os.environ.get("SLURMD_NODENAME") or os.uname().nodename
        out = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-w", node, "-t", "RUNNING", "-o", "%i"],
                             capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            return
        others = [j for j in out.stdout.split() if j and j != os.environ.get("SLURM_JOB_ID")
                  and j != f"{os.environ.get('SLURM_ARRAY_JOB_ID')}_{os.environ.get('SLURM_ARRAY_TASK_ID')}"]
        if others:
            print(f"[stage] keeping local copy ({len(others)} other task(s) running on {node})", flush=True)
            return
        with open(local + ".lock", "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            shutil.rmtree(local, ignore_errors=True)
        print(f"[stage] removed local copy {local} (last task on {node})", flush=True)
    except Exception as ex:  # noqa
        print(f"[stage] cleanup skipped ({ex})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "count", "cmd", "run", "smoke", "names"])
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--tiers", default=os.environ.get("TIERS", "1,2,3"))
    ap.add_argument("--data_root", default=os.environ.get("DATA_ROOT", os.path.join(PROJECT_DIR, "data")))
    ap.add_argument("--out_root", default=os.environ.get("OUT_ROOT", os.path.join(PROJECT_DIR, "output")))
    ap.add_argument("--num_workers", type=int, default=int(os.environ.get("NUM_WORKERS", "8")))
    ap.add_argument("--extra", default=os.environ.get("GRID_EXTRA_ARGS", ""),
                    help="extra CLI args appended to every run (used for local CPU tests)")
    a = ap.parse_args()
    exps = selected(a.tiers)

    if a.action == "count":
        print(len(exps))
    elif a.action == "names":
        print("\n".join(e["name"] for e in exps))
    elif a.action == "list":
        print(f"{'idx':>3}  {'tier':>4}  {'name':<22} description")
        for i, e in enumerate(exps):
            print(f"{i:>3}  {e['tier']:>4}  {e['name']:<22} {e['desc']}")
    elif a.action in ("cmd", "run"):
        if a.index >= len(exps):
            sys.exit(f"[grid] index {a.index} out of range: tiers '{a.tiers}' contain only {len(exps)} runs")
        e = exps[a.index]
        data_root = stage_data_local(a.data_root) if a.action == "run" else a.data_root
        cmd = build_cmd(e, data_root, a.out_root, a.num_workers, a.extra)
        print(f"[grid] run {a.index}: {e['name']} (tier {e['tier']}) -> {e['desc']}", flush=True)
        print(" ".join(shlex.quote(c) for c in cmd), flush=True)
        if a.action == "run":
            env = dict(os.environ)
            env["PYTHONPATH"] = os.path.join(PROJECT_DIR, "bimodal_exps") + os.pathsep + env.get("PYTHONPATH", "")
            rc = subprocess.call(cmd, env=env)
            cleanup_local(data_root, a.data_root)
            sys.exit(rc)
    elif a.action == "smoke":
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(PROJECT_DIR, "bimodal_exps") + os.pathsep + env.get("PYTHONPATH", "")
        smoke_root = os.path.join(a.out_root, "_smoke")
        failed = []
        for name in SMOKE_NAMES:
            e = next(x for x in EXPERIMENTS if x["name"] == name)
            import shutil
            shutil.rmtree(os.path.join(smoke_root, name), ignore_errors=True)   # fresh logs -> clean speed estimate
            cmd = build_cmd(e, a.data_root, smoke_root, a.num_workers, SMOKE_EXTRA + " " + a.extra)
            print(f"\n========== SMOKE: {name} ==========\n" + " ".join(cmd), flush=True)
            rc = subprocess.call(cmd, env=env)
            ok = rc == 0 and os.path.exists(os.path.join(smoke_root, name, "final_metrics.json"))
            print(f"========== SMOKE {name}: {'OK' if ok else 'FAILED (rc=%d)' % rc} ==========", flush=True)
            if not ok:
                failed.append(name)
        # ---- speed estimate from the iteration log of the first smoke run ----
        try:
            import json
            recs = [json.loads(l) for l in open(os.path.join(smoke_root, SMOKE_NAMES[0], "iter_log.jsonl"))]
            r = [x for x in recs if x["epoch"] == 1]
            if len(r) >= 2:
                sec_per_it = (r[-1]["elapsed_h"] - r[0]["elapsed_h"]) * 3600 / max(r[-1]["iter"] - r[0]["iter"], 1)
                print(f"\n[speed] ~{sec_per_it:.3f} s/iteration -> ~{sec_per_it * 781 / 60:.1f} min/epoch "
                      f"-> ~{sec_per_it * 781 * 30 / 3600:.1f} h training per 30-epoch run (+ ~10% evaluation)")
        except Exception as ex:  # noqa
            print("[speed] could not estimate:", ex)
        if failed:
            print("\nSMOKE TEST FAILED for:", failed)
            sys.exit(1)
        print("\nSMOKE TEST PASSED - all code paths work on this machine.")


if __name__ == "__main__":
    main()
