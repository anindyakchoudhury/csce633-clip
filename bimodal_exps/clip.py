"""
=====================================================================================
 CSCE 633 Fall 2026 project - Improving CLIP training (CC3M-100k, RN50 + DistilBERT)
=====================================================================================
Training / evaluation entry point. Built on the official course codebase
(github.com/xywei00/csce689_iSogCLR); every change is marked [CSCE633].

What one call of this script does (training mode):
  1. builds the CC3M-100k train set, the MSCOCO-5k retrieval val set and the
     ImageNet zero-shot val set;
  2. builds the CLIP model (ResNet-50 + DistilBERT + 2 linear heads) with the
     chosen loss (--ita_type) and optimizer (--opt);
  3. trains for --epochs (fixed to 30 by the project) with batch 128 (fixed);
  4. every --eval_every epochs evaluates BOTH the raw weights and an EMA
     (exponential moving average / Polyak-averaged) copy of the weights on
     COCO retrieval (I2T R@1, T2I R@1) and ImageNet zero-shot top-1, and keeps
     the best checkpoint by the PROJECT METRIC = mean(I2T R@1, T2I R@1, ZS top-1);
  5. at the end re-evaluates the best candidates on the FULL validation sets in
     fp32 (same protocol as the official evaluation) and writes final_metrics.json;
  6. supports automatic RESUME (checkpoint_last.pth) and SKIPS runs that are
     already finished (final_metrics.json exists) -> safe to resubmit jobs.

Files written to --output_dir:
  args.json, run_info.json        configuration + hardware
  iter_log.jsonl                  training loss / lr / tau every --log_every iterations
  train_log.jsonl                 per-epoch training summary (loss, time, gamma, ...)
  eval_log.jsonl                  per-evaluation metrics for raw and EMA weights
  final_metrics.json              full-validation metrics of the selected checkpoint
  checkpoint_best.pth             {'model': state_dict} -> loadable by official eval
  tau_final.npz                   (iSogCLR only) learned per-sample temperatures

Evaluation-only mode (same flags as the official eval.slurm):
  python clip.py ... --evaluate --checkpoint path/to/checkpoint_best.pth \
                     --zs_dataset imagenet --zs_datafolder <imagenet/val>
"""
import warnings
def warn(*args, **kwargs):
    pass
warnings.warn = warn

import argparse
import copy
import datetime
import json
import math
import os
import random
import socket
import sys
import time
from contextlib import nullcontext
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "true"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.utils.data import Subset
from torchvision import transforms, datasets

from models.model_clip import CLIP
from transformers import AutoTokenizer, RobertaTokenizer

import utils
from dataset import create_train_dataset, create_val_dataset, create_sampler, create_train_loader, create_val_loader
from scheduler import create_scheduler
from optim import create_optimizer
from zeroshot_transfer.classes import CIFAR10_CLASSES, CIFAR100_CLASSES, IMAGENET_CLASSES


# =====================================================================================
# Small helpers
# =====================================================================================
def autocast_ctx(enabled):
    """Mixed precision (fp16) context on GPU; no-op on CPU or when AMP is off."""
    if enabled and torch.cuda.is_available():
        return torch.cuda.amp.autocast()
    return nullcontext()


def append_jsonl(path, record):
    """Append one JSON record per line (easy to parse later with pandas)."""
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def atomic_torch_save(obj, path):
    """Write to a temp file then rename -> a crash never leaves a half-written checkpoint."""
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def project_score(m):
    """PROJECT METRIC used for ranking: mean of I2T R@1, T2I R@1 and zero-shot top-1 (all in %)."""
    return (m["txt_r1"] + m["img_r1"] + m["zeroshot_top1"]) / 3.0


SUBMISSION_PREFIXES = ("visual_encoder.", "text_encoder.", "vision_proj.", "text_proj.")


def submission_state_dict(model):
    """
    Only the encoder + projection weights are needed for evaluation. We drop the
    loss-specific entries (criterion.*, learnable temperature) so the checkpoint
    loads cleanly into the official CLIP class whatever --ita_type the graders use.
    """
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith(SUBMISSION_PREFIXES)}


def criterion_tensor_state(criterion):
    """Per-sample memories of SogCLR/iSogCLR (s_I, s_T, b_I, b_T, tau_I, u_I, ...) for resuming."""
    # nn.Parameters (e.g. a learnable temperature shared with the model) are restored with the
    # model state_dict instead -> skip them here, otherwise the link to the model would break.
    return {k: v.detach().clone() for k, v in vars(criterion).items()
            if torch.is_tensor(v) and not isinstance(v, nn.Parameter)}


def load_criterion_tensor_state(criterion, state, device):
    for k, v in state.items():
        setattr(criterion, k, v.to(device))


# =====================================================================================
# EMA of the weights  [CSCE633 ADDITION]
#   w_ema <- d * w_ema + (1 - d) * w      after every optimizer step
#   Class link: iterate averaging / moving averages from the stochastic optimization
#   lectures (averaged SGD iterates reduce the variance of the final solution).
#   It costs no extra training time; we evaluate raw and EMA weights and keep the
#   better one, so "EMA vs raw" is a free ablation in every run.
# =====================================================================================
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        # warm-up of the decay: early on the average follows the model more closely
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, ema_v in self.module.state_dict().items():
            if not k.startswith(SUBMISSION_PREFIXES):
                continue  # loss memories / temperatures are not averaged
            v = msd[k]
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                ema_v.copy_(v)  # e.g. BatchNorm num_batches_tracked

    def state_dict(self):
        return {"updates": self.updates, "module": submission_state_dict(self.module)}

    def load_state_dict(self, sd):
        self.updates = sd["updates"]
        self.module.load_state_dict(sd["module"], strict=False)


# =====================================================================================
# Schedule for the moving-average parameter gamma of SogCLR / iSogCLR  [CSCE633]
#   gamma is the "inner step size" of the stochastic estimator u_i of the global
#   normalizer g_i. Each sample is seen only once per epoch (30 updates in total),
#   so gamma trades off STALENESS (small gamma, u lags behind a changing model)
#   against VARIANCE (large gamma, u ~ noisy mini-batch estimate).
#   'constant' : gamma = --sogclr_gamma (official default 0.8)
#   'cosine'   : gamma decays from --sogclr_gamma to --gamma_min over
#                --gamma_decay_epochs epochs (decreasing step size, like the cosine
#                learning-rate schedule from the lecture / FastCLIP's inner LR).
#   NOTE: the loss code ignores gamma in epoch 0 (u is initialised with g_hat).
# =====================================================================================
def gamma_at_epoch(args, epoch):
    if args.gamma_schedule == "constant":
        return args.sogclr_gamma
    e = min(epoch, args.gamma_decay_epochs)
    return args.gamma_min + 0.5 * (args.sogclr_gamma - args.gamma_min) * (1 + math.cos(math.pi * e / args.gamma_decay_epochs))


# =====================================================================================
# One training epoch
# =====================================================================================
def train(model, data_loader, optimizer, tokenizer, epoch, max_epoch, warmup_steps, device, scheduler,
          grad_scaler, args, ema=None, global_step=0, iter_log_path=None, run_start=None):
    model.train()
    header = 'Train Epoch: [{}]'.format(epoch)
    step_size = 100                                # official: warmup LR updated every 100 iterations
    warmup_iterations = warmup_steps * step_size   # = 500 iterations of linear warmup in epoch 0

    groups = {g.get("name", str(i)): g for i, g in enumerate(optimizer.param_groups)}
    loss_sum, n_seen, t0 = 0.0, 0, time.time()
    tau_i_sum, tau_t_sum = 0.0, 0.0
    n_iters = len(data_loader)

    data_wait = 0.0                      # [CSCE633] seconds the GPU waited for the data loader
    t_wait = time.time()
    for i, (image, text, idx, text_idx) in enumerate(data_loader):
        data_wait += time.time() - t_wait    # loss.item() below syncs the GPU, so this is real waiting time
        optimizer.zero_grad(set_to_none=True)

        # ---- move the batch to the GPU and tokenize the captions (max 30 tokens, official setting) ----
        image = image.to(device, non_blocking=True)
        if args.channels_last:
            image = image.contiguous(memory_format=torch.channels_last)
        idx = idx.to(device, non_blocking=True)
        text_idx = text_idx.to(device, non_blocking=True)
        text_input = tokenizer(text, padding='max_length', truncation=True, max_length=30, return_tensors="pt").to(device)

        # ---- official rule: temperature-network LR = base LR / 10 (only if such a group exists) ----
        if "temp_net" in groups:
            groups["temp_net"]["lr"] = optimizer.param_groups[0]["lr"] / 10.0

        # ---- forward (loss is computed in fp32 inside the model) + backward + optimizer step ----
        with autocast_ctx(grad_scaler is not None):
            loss_ita, info_dict = model(image, text_input, idx=idx, text_idx=text_idx, epoch=epoch, max_epoch=max_epoch)

        # a rare inf/NaN batch under AMP is skipped; a diverging run (many in a row) is stopped
        if not torch.isfinite(loss_ita):
            train.bad_batches = getattr(train, "bad_batches", 0) + 1
            print(f"[warn] non-finite loss at epoch {epoch} iter {i} (#{train.bad_batches}) -> batch skipped", flush=True)
            if train.bad_batches > 50:
                raise FloatingPointError("more than 50 non-finite losses: training diverged")
            optimizer.zero_grad(set_to_none=True)
            t_wait = time.time()
            continue

        if grad_scaler is None:
            loss_ita.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()
        else:
            grad_scaler.scale(loss_ita).backward()
            if args.clip_grad > 0:
                grad_scaler.unscale_(optimizer)        # clip the TRUE gradient, not the scaled one
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            grad_scaler.step(optimizer)
            grad_scaler.update()

        # ---- EMA of the weights (after the step) ----
        if ema is not None:
            ema.update(model)

        global_step += 1
        loss_val = loss_ita.item()
        loss_sum += loss_val
        n_seen += 1
        tau_i_sum += float(info_dict.get("avg_image_tau", 0.0))
        tau_t_sum += float(info_dict.get("avg_text_tau", 0.0))

        # ---- iteration log (for loss curves) ----
        if i % args.log_every == 0 or i == n_iters - 1:
            rec = {"epoch": epoch, "iter": i, "global_step": global_step, "loss": loss_val,
                   "lr": optimizer.param_groups[0]["lr"],
                   "tau_img": float(info_dict.get("avg_image_tau", 0.0)),
                   "tau_txt": float(info_dict.get("avg_text_tau", 0.0)),
                   "elapsed_h": (time.time() - run_start) / 3600.0 if run_start else None}
            rec.update({k: v for k, v in info_dict.items() if k.startswith('diag_')})   # [CSCE633 DIAG]
            if iter_log_path:
                append_jsonl(iter_log_path, rec)
            speed = (i + 1) / max(time.time() - t0, 1e-6)
            eta = (n_iters - i - 1) / max(speed, 1e-6)
            wait_pct = 100.0 * data_wait / max(time.time() - t0, 1e-6)
            rec["data_wait_pct"] = wait_pct
            print(f"{header} [{i:>4}/{n_iters}] loss {loss_val:.4f} lr {rec['lr']:.2e} "
                  f"tau {rec['tau_img']:.4f}/{rec['tau_txt']:.4f} | {speed:.2f} it/s, data-wait {wait_pct:.0f}%, "
                  f"eta {eta/60:.1f} min"
                  + (f" | eps-factor {rec['diag_fac_mean']:.3f}" if 'diag_fac_mean' in rec else ""), flush=True)

        # ---- official warmup: linear LR increase during the first 500 iterations of epoch 0 ----
        if epoch == 0 and i % step_size == 0 and i <= warmup_iterations and scheduler is not None:
            scheduler.step(i // step_size)

        if args.max_iters_per_epoch > 0 and i + 1 >= args.max_iters_per_epoch:
            break   # only used by the smoke test
        t_wait = time.time()

    stats = {"loss": loss_sum / max(n_seen, 1), "epoch_time_min": (time.time() - t0) / 60.0,
             "avg_tau_img": tau_i_sum / max(n_seen, 1), "avg_tau_txt": tau_t_sum / max(n_seen, 1),
             "lr_end": optimizer.param_groups[0]["lr"], "iters": n_seen,
             "data_wait_pct": 100.0 * data_wait / max(time.time() - t0, 1e-6)}
    return stats, global_step


# =====================================================================================
# Zero-shot classification data loader (official transforms, optional subset)
# =====================================================================================
def create_zeroshot_dataloader(dataset_name, data_folder, image_size, max_samples=0, num_workers=8, batch_size=256):
    assert dataset_name in ['cifar10', 'cifar100', 'imagenet']
    if dataset_name == 'cifar10':
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    elif dataset_name == 'cifar100':
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
    else:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    # identical to the official evaluation transform (do not change -> comparable numbers)
    val_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    if dataset_name == 'cifar10':
        dataset = datasets.CIFAR10(root=data_folder, download=False, train=False, transform=val_transform)
    elif dataset_name == 'cifar100':
        dataset = datasets.CIFAR100(root=data_folder, download=False, train=False, transform=val_transform)
    else:
        dataset = datasets.ImageFolder(root=data_folder, transform=val_transform)

    # [CSCE633] evenly spaced subset (ImageFolder is sorted by class -> roughly class-balanced)
    if max_samples and 0 < max_samples < len(dataset):
        keep = np.unique(np.linspace(0, len(dataset) - 1, max_samples).astype(int)).tolist()
        dataset = Subset(dataset, keep)

    kw = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    if num_workers > 0:
        kw["prefetch_factor"] = 4
    data_loader = torch.utils.data.DataLoader(dataset, **kw)
    data_loader.num_samples = len(dataset)
    return data_loader


# =====================================================================================
# Zero-shot transfer (same math as the official code, batched for speed):
#   class embedding = normalize( mean_over_templates( normalize(text_emb(template(c))) ) )
#   prediction      = argmax_c  < image_emb , class_emb_c >
# =====================================================================================
@torch.no_grad()
def zeroshot_transfer(model, data_loader, dataset_name, tokenizer, device, use_amp=False, channels_last=False,
                      num_templates=0):
    model.eval()
    config = {'cifar10': CIFAR10_CLASSES, 'cifar100': CIFAR100_CLASSES, 'imagenet': IMAGENET_CLASSES}[dataset_name]
    classes, templates = config["classes"], config["templates"]
    if num_templates and num_templates > 0:      # local CPU tests only; real runs use all 10 templates
        templates = templates[:num_templates]

    prompts = [template(c) for c in classes for template in templates]
    embs = []
    for s in range(0, len(prompts), 1000):
        text_inputs = tokenizer(prompts[s:s + 1000], padding='max_length', truncation=True, max_length=30,
                                return_tensors="pt").to(device)
        with autocast_ctx(use_amp):
            embs.append(model.encode_text(text_inputs).float())
    embs = torch.cat(embs).view(len(classes), len(templates), -1)
    class_emb = F.normalize(embs.mean(dim=1), dim=-1).t()          # [d, num_classes]

    topk = [1, 3, 5, 10]
    correct = {k: 0 for k in topk}
    for image, label in data_loader:
        image, label = image.to(device, non_blocking=True), label.to(device, non_blocking=True)
        if channels_last:
            image = image.contiguous(memory_format=torch.channels_last)
        with autocast_ctx(use_amp):
            img_emb = model.encode_image(image).float()
        logits = img_emb @ class_emb
        ranks = logits.topk(max(topk), 1)[1].T
        predictions = ranks == label
        for k in topk:
            correct[k] += torch.sum(torch.any(predictions[:k], dim=0)).item()

    return {f"zeroshot_top{k}": 100.0 * correct[k] / data_loader.num_samples for k in topk}


# =====================================================================================
# Image-text retrieval on MSCOCO (Recall@K). Equivalent to the official
# evaluation()+itm_eval() for K <= 10 (verified in tests/test_eval_equivalence.py)
# but fully vectorised.
#   I2T R@K: % of images whose top-K retrieved captions contain one of its 5 captions
#   T2I R@K: % of captions whose top-K retrieved images contain its image
# =====================================================================================
@torch.no_grad()
def retrieval_eval(model, data_loader, tokenizer, device, use_amp=False, channels_last=False):
    model.eval()
    texts = data_loader.dataset.text
    text_embeds = []
    for s in range(0, len(texts), 256):
        text_input = tokenizer(texts[s:s + 256], padding='max_length', truncation=True, max_length=30,
                               return_tensors="pt").to(device)
        with autocast_ctx(use_amp):
            text_embeds.append(model.encode_text(text_input).float())
    text_embeds = torch.cat(text_embeds)

    image_embeds = []
    for image, img_id in data_loader:
        image = image.to(device, non_blocking=True)
        if channels_last:
            image = image.contiguous(memory_format=torch.channels_last)
        with autocast_ctx(use_amp):
            image_embeds.append(model.encode_image(image).float())
    image_embeds = torch.cat(image_embeds)

    n_img, n_txt = image_embeds.shape[0], text_embeds.shape[0]
    txt2img = torch.tensor([data_loader.dataset.txt2img[t] for t in range(n_txt)], device=device)
    sims = image_embeds @ text_embeds.t()                                     # [n_img, n_txt]

    # image -> text: map the retrieved caption ids to their image id and check for a hit
    top_t = sims.topk(min(10, n_txt), dim=1).indices                          # [n_img, 10]
    hit_i2t = txt2img[top_t] == torch.arange(n_img, device=device)[:, None]
    # text -> image
    top_i = sims.t().topk(min(10, n_img), dim=1).indices                      # [n_txt, 10]
    hit_t2i = top_i == txt2img[:, None]

    res = {}
    for k in [1, 5, 10]:
        res[f"txt_r{k}"] = 100.0 * hit_i2t[:, :k].any(dim=1).float().mean().item()
        res[f"img_r{k}"] = 100.0 * hit_t2i[:, :k].any(dim=1).float().mean().item()
    res["txt_r_mean"] = (res["txt_r1"] + res["txt_r5"] + res["txt_r10"]) / 3
    res["img_r_mean"] = (res["img_r1"] + res["img_r5"] + res["img_r10"]) / 3
    res["r_mean"] = (res["txt_r_mean"] + res["img_r_mean"]) / 2
    return res


def evaluate_all(model, coco_loader, zs_loader, tokenizer, device, args, use_amp):
    """COCO retrieval + ImageNet zero-shot + project score."""
    t0 = time.time()
    m = retrieval_eval(model, coco_loader, tokenizer, device, use_amp, args.channels_last)
    m.update(zeroshot_transfer(model, zs_loader, args.zs_dataset, tokenizer, device, use_amp, args.channels_last,
                               args.zs_num_templates))
    m["score"] = project_score(m)
    m["eval_time_min"] = (time.time() - t0) / 60.0
    return m


# =====================================================================================
# main
# =====================================================================================
def main(args):
    out_dir = Path(args.output_dir)
    final_path = out_dir / "final_metrics.json"
    last_ckpt = out_dir / "checkpoint_last.pth"
    best_ckpt = out_dir / "checkpoint_best.pth"

    # ---- idempotency: a finished run is never retrained (safe to resubmit the whole grid) ----
    if not args.evaluate and final_path.exists() and not args.force:
        print(f"[skip] {final_path} exists -> run already finished. Use --force to retrain.")
        return
    if args.stop_after_epochs and (out_dir / "diag_done.json").exists() and not args.force:
        print("[skip] diagnostic run already finished (diag_done.json).")
        return

    if args.distributed:
        utils.init_distributed_mode(args)
    else:
        args.gpu = 0
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- reproducibility ----
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    # ---- run info (hardware, versions) for the report ----
    run_info = {"host": socket.gethostname(), "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "start_time": datetime.datetime.now().isoformat()}
    with open(out_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)
    print("Run info:", run_info, flush=True)

    # ------------------------------------------------------------------ datasets
    print("Creating datasets", flush=True)
    train_dataset = create_train_dataset('re', args)
    N = len(train_dataset)   # number of training pairs (100k) -> size of SogCLR/iSogCLR memories
    num_training = int(args.train_frac * N)
    train_dataset = Subset(train_dataset, list(range(num_training)))

    if args.tokenizer_path:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    elif args.text_encoder == 'roberta-large':
        tokenizer = RobertaTokenizer.from_pretrained(args.text_encoder)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.text_encoder)

    # in-training validation (possibly on subsets for speed) and full validation (final)
    coco_part = create_val_dataset('re', args, args.val_coco_file, args.coco_image_root, None, max_images=args.coco_eval_max)
    coco_full = create_val_dataset('re', args, args.val_coco_file, args.coco_image_root, None,
                                   max_images=args.coco_final_max)
    coco_part_loader = create_val_loader([coco_part], [None], [args.batch_size_test], [args.num_workers], [None])[0]
    coco_full_loader = create_val_loader([coco_full], [None], [args.batch_size_test], [args.num_workers], [None])[0]
    zs_part_loader = create_zeroshot_dataloader(args.zs_dataset, args.zs_datafolder, args.image_res,
                                                max_samples=args.zs_eval_max, num_workers=args.num_workers)
    zs_full_loader = create_zeroshot_dataloader(args.zs_dataset, args.zs_datafolder, args.image_res,
                                                max_samples=args.zs_final_max, num_workers=args.num_workers)
    print(f"train pairs: {num_training} | coco val images: {len(coco_part)}/{len(coco_full)} | "
          f"zero-shot images: {zs_part_loader.num_samples}/{zs_full_loader.num_samples}", flush=True)

    train_loader = create_train_loader(train_dataset, None, args.batch_size_train, args.num_workers, None)

    # ------------------------------------------------------------------ model
    print("Creating model", flush=True)
    model = CLIP(image_encoder=args.image_encoder, text_encoder=args.text_encoder, embed_dim=args.embed_dim,
                 init_model=args.init_model, bsz=args.batch_size_train * args.world_size,
                 world_size=args.world_size, ita_type=args.ita_type, sogclr_gamma=args.sogclr_gamma,
                 rho_I=args.rho_I, rho_T=args.rho_T, tau_init=args.tau_init,
                 eta_init=args.eta_init, beta_u=args.beta_u, temp=args.temp, learnable_temp=args.learnable_temp,
                 vicreg_sim_coeff=args.vicreg_sim_coeff, vicreg_std_coeff=args.vicreg_std_coeff,
                 personalized_tau=args.personalized_tau, use_temp_net=args.isogclr_temp_net, alpha=args.alpha,
                 distributed=args.distributed, N=N, enable_surrogate=args.sogclr_surrogate,
                 surrogate_c=args.surrogate_c, isogclr_tau_lr=args.isogclr_tau_lr,
                 sogclr_eps_mode=args.sogclr_eps_mode)
    model = model.to(device)
    if args.diag:
        model.criterion.diag = True   # [CSCE633 DIAG] log epsilon-suppression / tau-gradient statistics
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)   # faster convolutions with AMP on V100/A100

    # ------------------------------------------------------------------ evaluation-only mode
    if args.evaluate:
        assert len(args.checkpoint) > 0, "--evaluate needs --checkpoint"
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        msg = model.load_state_dict(checkpoint['model'], strict=False)
        print('loaded checkpoint from %s' % args.checkpoint)
        print('missing keys (should only be criterion/temp):', [k for k in msg.missing_keys if k.startswith(SUBMISSION_PREFIXES)])
        m = evaluate_all(model, coco_full_loader, zs_full_loader, tokenizer, device, args, use_amp=False)
        print("FULL VALIDATION:", json.dumps(m, indent=2))
        with open(out_dir / "eval_results.json", "w") as f:
            json.dump(m, f, indent=2)
        return

    # ------------------------------------------------------------------ optimizer / scheduler / AMP / EMA
    optimizer = create_optimizer(args, model)
    print("param groups:", [(g.get('name'), len(g['params']), g['lr'], g['weight_decay']) for g in optimizer.param_groups])
    lr_scheduler, _ = create_scheduler(args, optimizer)
    grad_scaler = torch.cuda.amp.GradScaler() if (args.use_amp and torch.cuda.is_available()) else None
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None

    max_epoch = args.epochs
    warmup_steps = args.warmup_epochs
    start_epoch, global_step, elapsed_before = 0, 0, 0.0
    best = {"score": -1.0, "epoch": -1, "source": None}

    # ------------------------------------------------------------------ resume (if a previous job was interrupted)
    if last_ckpt.exists() and not args.no_resume:
        print(f"Resuming from {last_ckpt}", flush=True)
        ck = torch.load(last_ckpt, map_location='cpu')
        model.load_state_dict(ck["model"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        if grad_scaler is not None and ck.get("grad_scaler") is not None:
            grad_scaler.load_state_dict(ck["grad_scaler"])
        if ema is not None and ck.get("ema") is not None:
            ema.load_state_dict(ck["ema"])
        load_criterion_tensor_state(model.criterion, ck["criterion_tensors"], device)
        start_epoch = ck["epoch"] + 1
        global_step = ck["global_step"]
        elapsed_before = ck.get("elapsed_sec", 0.0)
        best = ck.get("best", best)
        # restore the LR exactly as at the end of the previous epoch
        lr_scheduler.step(start_epoch + warmup_steps)

    iter_log = out_dir / "iter_log.jsonl"
    train_log = out_dir / "train_log.jsonl"
    eval_log = out_dir / "eval_log.jsonl"
    run_start = time.time() - elapsed_before

    print("Start training", flush=True)
    for epoch in range(start_epoch, max_epoch):
        # ---- gamma schedule for the moving averages of SogCLR / iSogCLR ----
        cur_gamma = None
        if hasattr(model.criterion, "gamma"):
            cur_gamma = gamma_at_epoch(args, epoch)
            model.criterion.gamma = cur_gamma

        train_stats, global_step = train(model, train_loader, optimizer, tokenizer, epoch, max_epoch, warmup_steps,
                                         device, lr_scheduler, grad_scaler, args, ema=ema, global_step=global_step,
                                         iter_log_path=iter_log, run_start=run_start)
        rec = {"epoch": epoch, "gamma": cur_gamma, "elapsed_h": (time.time() - run_start) / 3600.0, **train_stats}
        append_jsonl(train_log, rec)
        print("Epoch summary:", rec, flush=True)

        # ---- periodic validation of raw and EMA weights; keep the best by the project metric ----
        do_eval = ((epoch + 1) % args.eval_every == 0) or (epoch + 1 == max_epoch)
        if do_eval:
            candidates = [("raw", model)] + ([("ema", ema.module)] if ema is not None else [])
            for source, net in candidates:
                m = evaluate_all(net, coco_part_loader, zs_part_loader, tokenizer, device, args, use_amp=args.use_amp)
                m.update({"epoch": epoch, "model": source, "global_step": global_step,
                          "elapsed_h": (time.time() - run_start) / 3600.0})
                append_jsonl(eval_log, m)
                print(f"[eval] epoch {epoch} {source}: I2T R@1 {m['txt_r1']:.2f} | T2I R@1 {m['img_r1']:.2f} | "
                      f"ZS top1 {m['zeroshot_top1']:.2f} | score {m['score']:.3f}", flush=True)
                if m["score"] > best["score"]:
                    best = {"score": m["score"], "epoch": epoch, "source": source}
                    atomic_torch_save({"model": submission_state_dict(net), "epoch": epoch, "source": source,
                                       "score_partial_val": m["score"], "args": vars(args)}, best_ckpt)
            net = None
            model.train()

        # ---- LR schedule (official: cosine over epochs after the warmup) ----
        lr_scheduler.step(epoch + warmup_steps + 1)

        # ---- checkpoint for resuming: every --ckpt_every epochs (~1.1 GB each, written to network storage) ----
        if ((epoch + 1) % args.ckpt_every == 0) or (epoch + 1 == max_epoch):
            atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "grad_scaler": grad_scaler.state_dict() if grad_scaler is not None else None,
                               "ema": ema.state_dict() if ema is not None else None,
                               "criterion_tensors": criterion_tensor_state(model.criterion),
                               "epoch": epoch, "global_step": global_step, "best": best,
                               "elapsed_sec": time.time() - run_start}, last_ckpt)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---- [CSCE633 DIAG] short diagnostic runs stop here (no final evaluation) ----
        if args.stop_after_epochs and epoch + 1 >= args.stop_after_epochs:
            with open(out_dir / "diag_done.json", "w") as f:
                json.dump({"epochs": epoch + 1, "hours": (time.time() - run_start) / 3600.0}, f)
            print(f"[diag] stopped after {epoch + 1} epochs", flush=True)
            return

    train_hours = (time.time() - run_start) / 3600.0

    # ---- learned per-sample temperatures (iSogCLR) for the histogram figure ----
    crit = model.criterion
    if hasattr(crit, "tau_I") and torch.is_tensor(crit.tau_I):
        np.savez_compressed(out_dir / "tau_final.npz", tau_image=crit.tau_I[:N].cpu().numpy(),
                            tau_text=crit.tau_T[:N].cpu().numpy())

    # ------------------------------------------------------------------ final model selection on FULL validation
    # Candidates: the best checkpoint by the partial validation + the final raw and EMA weights.
    print("Final full-validation of the candidates (fp32, official protocol)", flush=True)
    finals = []
    best_sd = torch.load(best_ckpt, map_location='cpu')
    cand = [("best_partial", best_sd["model"], best_sd["epoch"], best_sd["source"]),
            ("last_raw", submission_state_dict(model), max_epoch - 1, "raw")]
    if ema is not None:
        cand.append(("last_ema", submission_state_dict(ema.module), max_epoch - 1, "ema"))
    eval_net = ema.module if ema is not None else model
    seen = set()
    for tag, sd, ep, src in cand:
        key = (ep, src)
        if key in seen:
            continue
        seen.add(key)
        eval_net.load_state_dict(sd, strict=False)
        m = evaluate_all(eval_net, coco_full_loader, zs_full_loader, tokenizer, device, args, use_amp=False)
        m.update({"candidate": tag, "epoch": ep, "source": src})
        finals.append((m, sd))
        print(f"[final] {tag} (epoch {ep}, {src}): score {m['score']:.3f}", flush=True)

    m_best, sd_best = max(finals, key=lambda x: x[0]["score"])
    atomic_torch_save({"model": sd_best, "epoch": m_best["epoch"], "source": m_best["source"],
                       "score_full_val": m_best["score"], "args": vars(args)}, best_ckpt)
    final = {**m_best, "train_hours": train_hours, "gpu": run_info["gpu"],
             "all_candidates": [f[0] for f in finals], "run_name": out_dir.name}
    with open(final_path, "w") as f:
        json.dump(final, f, indent=2)
    print("FINAL:", json.dumps({k: final[k] for k in ['txt_r1', 'img_r1', 'zeroshot_top1', 'score', 'epoch', 'source']}), flush=True)

    # ---- free disk space: the resume checkpoint (~1 GB) is no longer needed ----
    if last_ckpt.exists() and not args.keep_last:
        last_ckpt.unlink()
    print('Training time {}'.format(str(datetime.timedelta(seconds=int(train_hours * 3600)))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # data path
    parser.add_argument('--data_path', default='./datasets')
    parser.add_argument('--ann_path', default='./clip_train')
    parser.add_argument('--train_file', default='cc3m_train_subset.json')
    parser.add_argument('--train_image_root', default='cc3m_subset_100k')
    parser.add_argument('--coco_subdir', default='mscoco_val/mscoco_val2014_subset_5k')

    # model config (FIXED by the project: resnet50 + distilbert, image_res 256, embed 256)
    parser.add_argument('--image_encoder', default='resnet50')
    parser.add_argument('--text_encoder', default='distilbert-base-uncased')
    parser.add_argument('--tokenizer_path', default='', help='only for local tests with a tiny fake model')
    parser.add_argument('--image_res', default=256, type=int)
    parser.add_argument('--embed_dim', default=256, type=int)

    # optimizer and scheduler
    parser.add_argument('--opt', default='adamW', help='adamW | rmsprop | sgd (Nesterov) | momentum | adam ...')
    parser.add_argument('--sched', default='cosine')
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument('--lr_temp_net', default=1e-6, type=float)
    parser.add_argument('--wd_temp_net', default=1e-3, type=float)
    parser.add_argument('--min_lr', default=1e-6, type=float)
    parser.add_argument('--warmup_lr', default=1e-5, type=float)
    parser.add_argument('--weight_decay', default=0.02, type=float)
    parser.add_argument('--decay_rate', default=1, type=float)
    parser.add_argument('--epochs', default=30, type=int)
    parser.add_argument('--warmup_epochs', default=5, type=int)
    parser.add_argument('--cooldown_epochs', default=0, type=int)
    parser.add_argument('--momentum', default=0.9, type=float, help='[CSCE633] SGD / Nesterov momentum')
    parser.add_argument('--rmsprop_momentum', default=0.0, type=float, help='[CSCE633] 0 = classic RMSProp')
    parser.add_argument('--clip_grad', default=0.0, type=float, help='[CSCE633] max grad-norm (0 = off)')
    parser.add_argument('--head_lr_mult', default=1.0, type=float, help='[CSCE633] LR multiplier for projection heads')
    parser.add_argument('--ema_decay', default=0.999, type=float, help='[CSCE633] EMA of weights (0 = off)')

    # training & test settings
    parser.add_argument('--use_amp', action='store_true')
    parser.add_argument('--init_model', action='store_true')
    parser.add_argument('--channels_last', action='store_true', help='[CSCE633] faster convs under AMP')
    parser.add_argument('--batch_size_train', default=128, type=int)
    parser.add_argument('--batch_size_test', default=128, type=int)
    parser.add_argument('--k_test', default=256, type=int)
    parser.add_argument('--num_workers', default=8, type=int, help='[CSCE633] data-loader processes')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--checkpoint', default='', type=str)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='env://')
    parser.add_argument('--distributed', action='store_true')
    parser.add_argument('--no-distributed', dest='distributed', action='store_false')
    parser.set_defaults(distributed=False)

    # [CSCE633] evaluation schedule / logging / bookkeeping
    parser.add_argument('--eval_every', default=3, type=int)
    parser.add_argument('--zs_eval_max', default=10000, type=int, help='ImageNet images used for in-training eval (0=all)')
    parser.add_argument('--zs_final_max', default=0, type=int, help='ImageNet images for final eval (0=all)')
    parser.add_argument('--coco_eval_max', default=0, type=int, help='COCO images for in-training eval (0=all 5k)')
    parser.add_argument('--coco_final_max', default=0, type=int, help='COCO images for final eval (0=all 5k)')
    parser.add_argument('--log_every', default=50, type=int)
    parser.add_argument('--zs_num_templates', default=0, type=int, help='TESTS ONLY: use the first k prompt templates')
    parser.add_argument('--random_init', action='store_true', help='TESTS ONLY: overrides --init_model (no download)')
    parser.add_argument('--max_iters_per_epoch', default=0, type=int, help='smoke tests only')
    parser.add_argument('--ckpt_every', default=3, type=int, help='[CSCE633] resume-checkpoint period (epochs)')
    parser.add_argument('--no_resume', action='store_true')
    parser.add_argument('--diag', action='store_true', help='[CSCE633 DIAG] log loss-internal statistics')
    parser.add_argument('--stop_after_epochs', default=0, type=int, help='[CSCE633 DIAG] stop early (0 = off)')
    parser.add_argument('--sogclr_eps_mode', default='official', choices=['official', 'fixed'])
    parser.add_argument('--keep_last', action='store_true')
    parser.add_argument('--force', action='store_true')

    # output path
    parser.add_argument('--output_dir', default='./output/clip_test')

    # loss config
    parser.add_argument('--ita_type', required=True, choices=['clip', 'cyclip', 'vicreg', 'sogclr', 'sogclr_dro',
                        'isogclr_new_v2', 'isogclr_new_v1', 'isogclr_new', 'onlineclr', 'siglip'])
    parser.add_argument('--vicreg_sim_coeff', default=25.0, type=float)
    parser.add_argument('--vicreg_std_coeff', default=25.0, type=float)
    parser.add_argument('--sogclr_gamma', default=0.8, type=float)
    parser.add_argument('--gamma_schedule', default='constant', choices=['constant', 'cosine'])
    parser.add_argument('--gamma_min', default=0.2, type=float)
    parser.add_argument('--gamma_decay_epochs', default=15, type=int)
    parser.add_argument('--sogclr_surrogate', action='store_true', help='[CSCE633] squared-hinge surrogate')
    parser.add_argument('--surrogate_c', default=1.0, type=float)
    parser.add_argument('--isogclr_tau_lr', default=1e-5, type=float, help='[CSCE633] iSogCLR tau step size')
    parser.add_argument('--rho_I', default=8.0, type=float)
    parser.add_argument('--rho_T', default=8.0, type=float)
    parser.add_argument('--eta_init', default=0.001, type=float)
    parser.add_argument('--tau_init', default=0.01, type=float)
    parser.add_argument('--beta_u', default=0.9, type=float)
    parser.add_argument('--temp', default=0.01, type=float)
    parser.add_argument('--learnable_temp', action='store_true')
    parser.add_argument('--personalized_tau', action='store_true')
    parser.add_argument('--isogclr_temp_net', action='store_true')
    parser.add_argument('--alpha', default=1.0, type=float)
    parser.add_argument('--train_frac', default=1.0, type=float)

    # zero-shot transfer
    parser.add_argument('--zs_dataset', default="imagenet", choices=['cifar10', 'cifar100', 'imagenet'])
    parser.add_argument('--zs_datafolder', default='./datasets/imagenet/val', type=str)

    args = parser.parse_args()
    if args.random_init:
        args.init_model = False

    args.train_file = os.path.join(args.ann_path, args.train_file)
    args.train_image_root = os.path.join(args.data_path, args.train_image_root)
    args.val_coco_file = os.path.join(args.ann_path, 'coco_val.json')
    args.coco_image_root = os.path.join(args.data_path, args.coco_subdir)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if not args.evaluate:
        json.dump(args.__dict__, open(os.path.join(args.output_dir, 'args.json'), 'w'), indent=2)

    main(args)
