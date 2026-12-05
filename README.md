# CSCE 633 (Fall 2026) Course Project: Improving CLIP Training

**Team:** Anindya Kishore Choudhury, _<teammate name>_
**Repo:** `github.com/anindyakchoudhury/csce633-clip` (the trained model is attached under **Releases**)

This README is for my teammate, and for anyone who wants to understand or rerun what we did. It covers
the problem, the math we used, every file in the repo, the settings of every run, how the whole thing
was set up to run on the Olympus cluster, and the exact commands to reproduce it.

---

## Contents

1. [Results in one table](#1-results-in-one-table)
2. [The problem](#2-the-problem)
3. [Definitions and the evaluation metric](#3-definitions-and-the-evaluation-metric)
4. [Theory: the losses, the optimizers and our changes](#4-theory-the-losses-the-optimizers-and-our-changes)
5. [Settings and parameters](#5-settings-and-parameters)
6. [The 20 experiments](#6-the-20-experiments)
7. [What each file does](#7-what-each-file-does)
8. [What we changed in the official code](#8-what-we-changed-in-the-official-code)
9. [How it runs on Olympus](#9-how-it-runs-on-olympus)
10. [How to reproduce (commands)](#10-how-to-reproduce-commands)
11. [Where the outputs are](#11-where-the-outputs-are)
12. [Limitations and honest notes](#12-limitations-and-honest-notes)
13. [Git notes](#13-git-notes)

---

## 1. Results in one table

All numbers are on the **validation** sets (MSCOCO 5k retrieval + ImageNet zero-shot), in %.
Score = mean of I2T R@1, T2I R@1 and zero-shot top-1 (the project's ranking metric).
Each run was evaluated on the full validation sets in fp32 at the end. The per-metric breakdown of
every run is in `results/tables/all_runs.md`.

| Rank | Run | What it is | Score | vs. baseline |
|---:|---|---|---:|---:|
| 1 | `isogclr_rho3` | **iSogCLR with ρ = 3** (our fix, see §4.5) | **17.93** | **+1.52** |
| 2 | `sogclr_tau003` | SogCLR with τ = 0.03 | 17.59 | +1.18 |
| 3 | `proposed_isogclr_s2` | iSogCLR ρ=3 + γ-cosine + head LR ×10 (seed 2) | 17.47 | +1.06 |
| 4 | `proposed_isogclr` | same as above (seed 42) | 17.35 | +0.94 |
| 5 | `isogclr_adamw` | iSogCLR, official ρ = 8 | 17.22 | +0.81 |
| 6 | `proposed_sogclr` | SogCLR + γ-cosine + head LR ×10 | 16.94 | +0.53 |
| 7 | `sogclr_gammacos` | SogCLR, γ cosine 1 → 0.2 | 16.68 | +0.27 |
| 8 | `sogclr_adamw_s2` | baseline, seed 2 | 16.60 | +0.19 |
| 9 | `sogclr_headlr10` | SogCLR, head LR ×10 | 16.51 | +0.10 |
| 10 | `sogclr_gamma1` | SogCLR, γ = 1 (no moving average) | 16.45 | +0.04 |
| 11 | **`sogclr_adamw`** | **baseline: official SogCLR + AdamW** | **16.41** | 0 |
| 12 | `proposed_sogclr_s2` | proposed SogCLR, seed 2 | 16.38 | −0.03 |
| 13 | `sogclr_sqh` | SogCLR with squared-hinge surrogate | 16.36 | −0.05 |
| 14 | `siglip_adamw` | SigLIP (pairwise logistic loss) | 15.67 | −0.74 |
| 15 | `clip_adamw` | CLIP loss, learnable τ | 15.16 | −1.25 |
| 16 | `sogclr_sgd` | SogCLR + SGD-Nesterov | 14.67 | −1.74 |
| 17 | `clip_adamw_fixedtau` | CLIP loss, fixed τ = 0.01 | 14.38 | −2.03 |
| 18 | `clip_rmsprop` | CLIP + RMSProp | 13.92 | −2.49 |
| 19 | `isogclr_rmsprop` | iSogCLR + RMSProp | 8.32 | −8.09 |
| 20 | `sogclr_rmsprop` | SogCLR + RMSProp | 8.19 | −8.22 |

Best model (`isogclr_rho3`, epoch 24, raw weights): **I2T R@1 14.90, T2I R@1 10.76, ZS top-1 28.12.**

**What we take from it**

- **Global losses beat mini-batch losses.** With batch size 128, iSogCLR > SogCLR > SigLIP > CLIP. This is
  what the theory in §4.2 predicts.
- **When the runs peak.** Looking at the averaged (EMA) weights, CLIP, SigLIP and most SogCLR variants are
  best around epochs 9–12 and lose 0.3–0.9 points after that. Only the iSogCLR runs keep improving until
  epochs 24–30.
- **ρ matters for iSogCLR.** With the official ρ = 8 (and τ step size 1e-5), the per-sample temperatures
  barely move: all 100k stay between 0.0086 and 0.0114. With ρ = 3 they really adapt (median 0.034; 6% go
  down to the minimum 0.005), and that is our best run (§4.5, `fig7`).
- **iSogCLR with ρ = 8 still beats SogCLR by 0.8**, even though its temperatures stay at about 0.01. So that
  gain does not come from the temperatures. The two official implementations differ in other details
  (for example how the moving average is normalized) that we did not isolate.
- **Weight averaging helps.** 17 of the 20 runs ended up selecting the EMA weights. The gain is biggest
  while the learning rate is still high, and for unstable runs (RMSProp: +1.4 to +2.1 points).
- **τ = 0.01 is too small here.** Fixed τ = 0.03 also gives +1.18. This agrees with iSogCLR ρ = 3, which
  pushes the learned temperatures up by itself.
- **Optimizer:** AdamW is clearly the best. Plain RMSProp was unstable (its best checkpoint was at epoch 3,
  and it got worse after that). SGD-Nesterov did reasonably well even without tuning.
- **Things that did not really help:** the γ-cosine schedule, the 10× head LR, and turning off the moving
  average (γ = 1). The gaps (≤ 0.3) are about the size of the seed-to-seed noise (baseline seeds:
  16.41 vs 16.60).

---

## 2. The problem

We train a **CLIP** model: an image encoder and a text encoder that map an image and its caption to nearby
points in a shared 256-dimensional space. Once trained, the same model can:

- retrieve the right caption for an image (and the right image for a caption), and
- classify images "zero-shot": embed the text "a photo of a {class}" for every class and pick the
  closest one, with no labeled training data.

Project rules (fixed, the same for every team):

| What | Value |
|---|---|
| Training data | 100k image–caption pairs from Conceptual Captions 3M (CC3M). No external data. |
| Image encoder | ResNet-50, ImageNet-pretrained, from `timm` |
| Text encoder | DistilBERT (`distilbert-base-uncased`), from HuggingFace |
| Batch size | **128** |
| Epochs | **30** |
| Validation | MSCOCO 5k (retrieval) + ImageNet validation (zero-shot) |
| Requirements | ≥ 2 optimizers, ≥ 3 loss functions, report + 10-min video, code + model |

The project is about the **loss function and the optimization**: how to train well when the batch is
small (128), even though contrastive learning normally wants very large batches.

---

## 3. Definitions and the evaluation metric

**Notation.** For pair $i$: image $x_i$, caption $z_i$. $h_i(w)$ is the normalized image embedding,
$e_i(w)$ the normalized text embedding ($\|h_i\| = \|e_i\| = 1$), and $w$ is all the parameters.
The similarity is the cosine $s_{ij} = h_i^\top e_j \in [-1, 1]$.

- **Positive pair:** $(x_i, z_i)$, an image with its own caption. We want $s_{ii}$ high.
- **Negative pair:** $(x_i, z_j)$ with $j \ne i$. We want $s_{ij}$ low.
- **Temperature τ:** divides the similarities before the exponential. A small τ makes the loss focus
  almost only on the hardest negatives.

**Metrics** (all in %):

- **I2T R@1 (image → text):** for each COCO image, rank all 25k captions by similarity. It counts as a hit
  if the top caption is one of the 5 true captions of that image.
- **T2I R@1 (text → image):** for each caption, rank all 5k images. It counts as a hit if the top image is
  the right one.
- **Zero-shot top-1:** for each ImageNet class, average the text embeddings of 10 prompt templates
  ("a photo of a {c}", …) and normalize. The prediction is the class whose embedding is closest to the
  image embedding.
- **Score** (what the project ranks on): $\text{score} = \frac{1}{3}\left(\text{I2T R@1} + \text{T2I R@1} + \text{ZS top-1}\right)$.

We also log R@5 and R@10, but they are not part of the score.

---

## 4. Theory: the losses, the optimizers and our changes

### 4.1 CLIP loss (mini-batch InfoNCE)

For image $i$ in a batch $B$ of size 128:

$$
L_{\text{CLIP}}(x_i) = \log\Big(\frac{1}{|B|}\sum_{j\in B}\exp\big((s_{ij}-s_{ii})/\tau\big)\Big)
$$

(plus the same thing for the text side). It is the softmax / multi-class logistic loss from class: the
"classes" of an image are the 128 captions in the batch, and the right class is its own caption. In the
original CLIP, τ is a learnable parameter.

### 4.2 Why the mini-batch version is biased (the main idea of SogCLR)

What we really want is to contrast each image with **all** $n-1$ negatives in the dataset:

$$
g(w; x_i) = \frac{1}{n-1}\sum_{j\ne i}\exp\big((s_{ij}-s_{ii})/\tau\big),\qquad
L_{\text{GCL}}(x_i) = \tau\log\big(\varepsilon + g(w;x_i)\big)
$$

This is the **Global Contrastive Loss (GCL)**. Its gradient is

$$
\nabla \tau\log(\varepsilon+g) = \tau\,\frac{\nabla g}{\varepsilon + g}.
$$

The trouble is the $g$ in the denominator. If we plug in the mini-batch estimate $\hat g$ (from 127
negatives), the gradient is biased. $1/x$ is convex, so by Jensen's inequality
$\mathbb E[1/\hat g] \ge 1/\mathbb E[\hat g]$.

**Small example.** Say the true $g = 1.0$, and the batch estimate is 0.5 or 1.5 with equal chance.
- The average of $\hat g$ is 1.0, which is fine (unbiased).
- The average of $1/\hat g$ is $(2 + 0.667)/2 = 1.333$, not 1.0. So the gradient is about 33% off,
  just from batch noise.

The smaller the batch, the noisier $\hat g$ and the bigger the bias.

### 4.3 SogCLR (the baseline)

SogCLR keeps one number per training sample, $u_i$ (one for images, one for texts; 100k each), and updates
it with an exponential moving average every time sample $i$ is in a batch:

$$
u_i \leftarrow (1-\gamma)\,u_i + \gamma\,\hat g_i ,\qquad
G = \frac{\tau}{m}\sum_{i\in B}\frac{1}{\varepsilon + u_i}\nabla \hat g_i
$$

$u_i$ averages the noisy estimates over many visits, so $1/u_i$ is a much better weight than
$1/\hat g_i$. In the code, the weights are $\exp((s_{ij}-s_{ii})/\tau - b_i)/u_i$, where $b_i$ is a
running maximum used so the exponential never overflows (log-sum-exp trick).

**Why the logged SogCLR / iSogCLR loss goes negative.** The code does not log the GCL value
$\tau\log(\varepsilon+g)$. It back-propagates the surrogate
$\frac{1}{B-1}\sum_j w_{ij}\,(s_{ij}-s_{ii})$ with the weights $w_{ij}$ held fixed (detached). Its gradient is exactly the
SogCLR estimator above, which is all that matters for training. Since the weights are non-negative and
average to about 1, this number is a weighted average of $(s_{ij}-s_{ii})$. It becomes negative as soon as
the positive pair is more similar than the (weighted) negatives, which is the goal. So a negative value
is expected, and the loss values cannot be compared across different losses. With a larger τ (ρ = 3,
τ = 0.03) the weights spread over more negatives, and the curve goes further below zero.

Important detail: each sample is seen **once per epoch**, so with 30 epochs each $u_i$ is updated only
30 times. γ trades staleness (small γ: $u_i$ lags behind a model that keeps changing) against noise
(large γ: $u_i \approx \hat g_i$). With **γ = 1**, $u_i$ is just the current batch estimate, i.e. no
moving average. That is our `sogclr_gamma1` ablation.

### 4.4 iSogCLR (individual temperatures, from DRO)

iSogCLR gives every image and every caption its own temperature $\tau_i$, and learns it:

$$
\min_{w,\{\tau_i\}}\ \frac1n\sum_i \Big[\tau_i \log g_i(w,\tau_i) + \rho\,\tau_i\Big]
$$

It comes from **KL-regularized distributionally robust optimization**. The term $\tau\log g$ is the
closed form of $\max_p \sum_j p_j \ell_j - \tau\,\mathrm{KL}(p\,\|\,\text{uniform})$. That is the same
KL problem as HW3.

### 4.5 Our analysis: why ρ = 8 does nothing at batch size 128

Let $x_j = (s_{ij}-s_{ii})/\tau$ and let $p = \text{softmax}(x)$ over the negatives. Take the derivative of
the per-sample objective with respect to τ:

$$
\frac{\partial}{\partial\tau}\Big[\tau\log g(\tau) + \rho\tau\Big]
= \log g - \mathbb E_p[x] + \rho
= \rho - \mathrm{KL}\big(p\,\|\,\text{uniform}\big).
$$

(Step: $\log g = \log\sum_j e^{x_j} - \log(B-1)$ and $\mathbb E_p[x] = \log\sum_j e^{x_j} - H(p)$, so
$\log g - \mathbb E_p[x] = H(p) - \log(B-1) = -\mathrm{KL}(p\|u)$.) We also checked this numerically
against the code's gradient.

The KL to a uniform distribution over $B-1 = 127$ items can be **at most $\log 127 \approx 4.84$**. So with
the official **ρ = 8**, the gradient is always positive and every τ just drifts down to its minimum. On top
of that, the official τ step size is $10^{-5}$, so in 30 visits τ hardly moves at all. So ρ = 8 never gives τ a
target to move toward.

With **ρ = 3** (< 4.84), the optimum is where $\mathrm{KL}(p\|u) = \rho$:
- a sample whose negatives are very "peaked" (some very hard negatives) gets a **larger** τ, and
- a sample with "easy" negatives gets a **smaller** τ.

We also raised the τ step size to $3\times10^{-4}$ so it can actually move in 30 visits (τ is kept in
[0.005, 0.05] by the code). This is run `isogclr_rho3`, our best run.

**What the runs actually showed** (`fig7_isogclr_temperatures`, `fig10_temperature_trajectory`):

| Run | τ after training (image side) |
|---|---|
| ρ = 8, step 1e-5 (official) | mean 0.0100, all between 0.0086 and 0.0114 |
| ρ = 3, step 3e-4 | median 0.034; 91% above 0.01; 6% at the minimum 0.005 |

Most samples are "peaked" (KL > 3 at τ = 0.01), so their τ grows until the softmax is flat enough; a
small group with no standout negative goes down to the minimum. This agrees with the separate finding
that a fixed τ = 0.03 beats τ = 0.01 for SogCLR (+1.18). Also, the learnable τ of CLIP and SigLIP ends
around 0.016–0.026 (`fig10`), so 0.01 is too small in general.

One correction to the simple picture above: the formula ρ − KL is exact when the code's estimate equals
the current batch (we checked that numerically). After epoch 0 the code uses the moving-average
estimate, so the measured gradient can have either sign. With ρ = 8 we expected every τ to shrink, but
it went slightly up for 59% of the samples. Either way, with step 1e-5 the total change is at most about
±0.0015, so the temperatures are effectively frozen at 0.01.

### 4.6 SigLIP (4th loss)

This is binary logistic regression (lecture 5) on every pair in the batch: label $y_{ij}=+1$ if $i=j$, else
$-1$, and logit $t\,s_{ij}+b$:

$$
L_{\text{SigLIP}} = -\frac1B\sum_{i,j}\log\sigma\big(y_{ij}(t\,s_{ij}+b)\big)
$$

$t$ and $b$ are learnable. $t$ starts at 10 as in the paper. The paper starts $b$ at −10, but that is about
the log-odds of a positive pair for a batch of ~32k. For our batch of 128 the prior is
$-\log(127) = -4.84$, so we start $b$ there. With −10, the 16k negatives got less than 1% of the initial
gradient (we measured it).

### 4.7 Squared-hinge SogCLR (extra variant)

The same as SogCLR but with $(s_{ij}-s_{ii})$ replaced by $[c + s_{ij}-s_{ii}]_+^2$ with $c=1$, the squared
hinge from the SVM lecture. This is an exploratory variant (`sogclr_sqh`).

### 4.8 Optimizers (lecture 8)

| Optimizer | Update idea | Our setting |
|---|---|---|
| **AdamW** | Adam (momentum + RMS scaling + bias correction) with weight decay **decoupled** from the gradient: $w \leftarrow w - \eta(\hat m/\sqrt{\hat v} + \lambda w)$ | lr 2e-4, wd 0.02 (official) |
| **RMSProp** | $v \leftarrow \alpha v + (1-\alpha)g^2$, $w \leftarrow w - \eta\, g/\sqrt{v}$; no momentum | lr 2e-4, α 0.99, L2 1e-4 |
| **SGD + Nesterov** | look-ahead momentum, $\beta = 0.9$ | lr 1e-2, L2 1e-4, gradient-norm clip 5 |

RMSProp and SGD use coupled L2 decay of 1e-4 instead of 0.02. With a normalized step (RMSProp), a coupled
0.02 penalty would be much bigger than the tiny contrastive gradients. That is the reason AdamW decouples
weight decay in the first place.

### 4.9 Other things we used

- **LR schedule (official):** linear warm-up from 1e-5 over the first 500 iterations, then cosine decay per
  epoch down to 1e-6.
- **EMA of the weights (iterate averaging):** $\bar w \leftarrow d\,\bar w + (1-d)\,w$ after every step,
  with $d = 0.999$ (warmed up as $\min(d, \frac{1+t}{10+t})$). We evaluate both the raw and the EMA
  weights and keep the better one. It costs no extra training time.
- **γ cosine schedule:** $\gamma_e = \gamma_{\min} + \tfrac12(\gamma_{\max}-\gamma_{\min})(1+\cos(\pi\min(e,15)/15))$,
  from 1.0 down to 0.2 over 15 epochs (a decreasing "inner" step size, like the cosine LR schedule).
- **Head LR × 10:** the two projection layers (2048→256 and 768→256) start random while the encoders are
  pretrained, so they get a 10× larger learning rate.

---

## 5. Settings and parameters

**The same for every run** (`COMMON` in `experiments/grid.py`):

| Parameter | Value | Note |
|---|---|---|
| epochs / batch size | 30 / 128 | fixed by the project |
| image resolution / embed dim | 256 / 256 | official defaults |
| caption length | 30 tokens | official |
| augmentation | random resized crop (scale 0.5–1.0, bicubic), horizontal flip, RandAugment(2, 7) | official, unchanged |
| lr / weight decay (AdamW) | 2e-4 / 0.02 | official |
| warm-up / schedule | 500 iterations from 1e-5 / cosine to 1e-6 | official |
| τ (SogCLR, CLIP-fixed) / τ init (iSogCLR) | 0.01 / 0.01 | official |
| γ (SogCLR, iSogCLR) | 0.8 | official |
| ρ (iSogCLR) | 8 (official); 3 in the `rho3` / `proposed_isogclr` runs | §4.5 |
| EMA decay | 0.999 | ours |
| evaluation during training | every 3 epochs, raw + EMA, COCO 5k + 5k ImageNet images | ours |
| mixed precision (AMP) + channels-last | on | speed; the loss itself is computed in fp32 |
| data-loader workers | 8 (= CPUs per GPU on Olympus) | the official code used 2 |
| seed | 42 (seed 2 for the `_s2` runs) | |

**Per-loss / per-optimizer presets** (`LOSS`, `OPT` in `experiments/grid.py`):

| Preset | Arguments |
|---|---|
| `clip` | `--ita_type clip --learnable_temp` |
| `sogclr` | `--ita_type sogclr` |
| `isogclr` | `--ita_type isogclr_new` |
| `siglip` | `--ita_type siglip` |
| `adamw` | `--opt adamW --lr 2e-4 --weight_decay 0.02` |
| `rmsprop` | `--opt rmsprop --lr 2e-4 --weight_decay 1e-4` |
| `sgd` | `--opt sgd --lr 1e-2 --momentum 0.9 --weight_decay 1e-4 --clip_grad 5` |
| `GAMMA_COS` | `--sogclr_gamma 1.0 --gamma_schedule cosine --gamma_min 0.2 --gamma_decay_epochs 15` |
| `HEAD10` | `--head_lr_mult 10` |
| `RHO3` | `--rho_I 3 --rho_T 3 --isogclr_tau_lr 3e-4` |

---

## 6. The 20 experiments

`python experiments/grid.py list` prints this. "Tier" is the order they ran in.

| # | Run | Tier | Loss | Optimizer | Extra |
|---:|---|---:|---|---|---|
| 0 | `sogclr_adamw` | 1 | SogCLR | AdamW | **baseline** |
| 1 | `clip_adamw` | 1 | CLIP (learnable τ) | AdamW | |
| 2 | `isogclr_adamw` | 1 | iSogCLR (ρ=8) | AdamW | |
| 3 | `siglip_adamw` | 1 | SigLIP | AdamW | |
| 4 | `sogclr_rmsprop` | 1 | SogCLR | RMSProp | |
| 5 | `clip_rmsprop` | 1 | CLIP | RMSProp | |
| 6 | `isogclr_rmsprop` | 1 | iSogCLR | RMSProp | |
| 7 | `sogclr_sgd` | 1 | SogCLR | SGD-Nesterov | |
| 8 | `sogclr_gamma1` | 2 | SogCLR | AdamW | γ = 1 (no moving average) |
| 9 | `sogclr_gammacos` | 2 | SogCLR | AdamW | γ cosine 1 → 0.2 |
| 10 | `sogclr_headlr10` | 2 | SogCLR | AdamW | head LR ×10 |
| 11 | `sogclr_tau003` | 2 | SogCLR | AdamW | τ = 0.03 |
| 12 | `isogclr_rho3` | 2 | iSogCLR | AdamW | ρ = 3, τ step 3e-4 |
| 13 | `proposed_sogclr` | 2 | SogCLR | AdamW | γ cosine + head ×10 |
| 14 | `proposed_isogclr` | 2 | iSogCLR | AdamW | ρ = 3 + γ cosine + head ×10 |
| 15 | `proposed_sogclr_s2` | 3 | = #13 | | seed 2 |
| 16 | `proposed_isogclr_s2` | 3 | = #14 | | seed 2 |
| 17 | `sogclr_adamw_s2` | 3 | = #0 | | seed 2 |
| 18 | `sogclr_sqh` | 3 | SogCLR squared hinge | AdamW | c = 1 |
| 19 | `clip_adamw_fixedtau` | 3 | CLIP, fixed τ = 0.01 | AdamW | |

Requirements check: 4 main losses (≥ 3 required) plus 2 variants, and 3 optimizers (≥ 2 required), including
a 3 loss × 2 optimizer factorial.

---

## 7. What each file does

```
clip633/
├── README.md                 this file
├── requirements.txt          pinned Python packages (torch 2.0.1+cu118, timm 0.9.7, transformers 4.34, ...)
├── requirements_original.txt the official course repo's list (kept for reference)
├── .gitignore                keeps data, outputs, checkpoints, the Python env and caches out of git
│
├── bimodal_exps/             training code (official course repo + our changes, marked [CSCE633])
│   ├── clip.py               MAIN SCRIPT: builds data + model, trains, evaluates every 3 epochs
│   │                         (raw + EMA), keeps the best checkpoint, resumes after a crash, skips finished
│   │                         runs, final fp32 evaluation on the full validation sets
│   ├── models/model_clip.py  the CLIP model: ResNet-50 + DistilBERT + 2 linear heads + the chosen loss
│   ├── models/losses.py      all losses: CLIP, SogCLR (+ squared hinge), iSogCLR, SigLIP, ...
│   ├── optim/optim_factory.py  parameter groups (no weight decay on biases/scalars, head-LR group)
│   │                         and the optimizers (AdamW, RMSProp, SGD-Nesterov, ...)
│   ├── scheduler/            warm-up + cosine LR schedule (official, from timm)
│   ├── dataset/              CC3M / COCO datasets, augmentation, data loaders
│   ├── zeroshot_transfer/classes.py  the 1000 ImageNet class names + the 10 prompt templates
│   └── utils.py              small helpers (official)
│
├── experiments/grid.py       ALL 20 experiments in one place (single source of truth). Also:
│                             builds the command for each run, runs the smoke test, and copies
│                             the data to the node's local disk when STAGE_LOCAL is on
├── analysis/analyze.py       reads every run's logs -> tables (.csv/.md/.tex), 10 figures (.png/.pdf),
│                             results/summary.md, and copies the best checkpoint to results/submission/
│
├── scripts/                  everything for Olympus
│   ├── config.sh             THE settings file: paths, Slurm partition/QOS/GPU, parallel runs, tiers
│   ├── env.sh                activates the Python env, sets paths, offline mode on compute nodes
│   ├── 00_setup_env.sh       one time: installs Miniforge + Python 3.10 env + packages, downloads weights
│   ├── 01_download_data.sh   one time: downloads + extracts the course data, then checks it
│   ├── check_setup.sh        prints Slurm partitions/QOS, checks the env, weights and data
│   ├── run_all.sh            THE ONE COMMAND: submits the smoke test + the training job array
│   ├── smoke_test.slurm      ~25 min GPU test of every code path + speed estimate
│   ├── train_array.slurm     one Slurm array task = one run from grid.py, then refreshes results/
│   ├── status.sh             progress table (epoch, latest/best score, hours) + queue
│   ├── analyze_now.sh        refresh results/ by hand
│   └── package_results.sh    makes results_bundle_<date>.tar.gz (results + logs, no checkpoints)
│
├── tests/                    run without a GPU
│   ├── make_fake_data.py     tiny fake dataset with the real folder layout + a tiny DistilBERT
│   ├── test_units.py         unit tests: losses, γ schedule, metric == official code, param groups
│   └── run_cpu_pipeline.sh   runs 10 grid configs + the analysis on CPU with fake data
│
└── results/                  generated (small, in git): summary.md, tables/, figures/, raw_logs/,
                              submission/ (best_model.pth is NOT in git, see Releases)
```

---

## 8. What we changed in the official code

The starting point is the official course repo (`github.com/xywei00/csce689_iSogCLR`, the code behind the
Colab link in the project PDF). Every change is marked `[CSCE633]` in the code. **The model architecture
and the evaluation protocol are not changed**, so our checkpoint loads in the official evaluation code.

**New features**
- SigLIP loss; squared-hinge option for SogCLR; γ schedule; head-LR multiplier; τ step size for iSogCLR exposed.
- EMA of the weights; evaluation every 3 epochs (raw + EMA); best-checkpoint selection; final full fp32 evaluation.
- Automatic resume (`checkpoint_last.pth`, saved every 3 epochs), and finished runs are skipped.
- Logging to JSON-lines files (`iter_log`, `train_log`, `eval_log`), including "data-wait %" (how long the
  GPU waited for data).
- Vectorized retrieval metric (gives exactly the same R@1/5/10 as the official `itm_eval`; checked in
  `tests/test_units.py`) and batched zero-shot prompts (much faster, same math).

**Bugs fixed in the official code**
- The training loader used only 2 workers, so the GPU waited for JPEG decoding. Now 8.
- A ~350 MB checkpoint was saved every epoch, which would have filled the scratch space. Now only the best + a resume file.
- `isogclr_new_v2` crashed (`rho_init` undefined).
- The learnable CLIP temperature (a scalar) got weight decay, because the test was `len(shape) == 1`. Now `<= 1`.
- VICReg / onlineCLR crashed on a single GPU (variable only defined in the multi-GPU branch).
- All `.cuda()` calls replaced by a device helper (so the tests run on CPU).
- The loss is computed in fp32 even under mixed precision ($\exp(x/0.01)$ is fragile in fp16).
- The temperature-network stub returned `None`; it now fails with a clear message.
- The SogCLR/iSogCLR negative mask is sliced to the real batch size (safe if a partial batch ever happens).

---

## 9. How it runs on Olympus

### 9.1 The cluster and what we used

- **GPUs:** V100-SXM2-32GB nodes (our runs landed on `ng09-athena` and `ng10-hermes`).
- **Slurm:** partition `gpu-research`, QOS `olympus-research-gpu`. That QOS allows at most **4 GPUs at the
  same time** per user, and asks for **8 CPUs per GPU**. Each run used 1 GPU, 8 CPUs and 48 GB RAM.
- **Storage:** everything lives on `/mnt/shared-scratch/Hu_J/anindyakchoudhury/coursework/CSCE633/clip633`
  (network storage, not backed up). The GPU nodes also have a big RAM disk at `/tmp` (tmpfs, ~200 GB free).
- **Login node:** only Python 3.6 and no conda. That is why the setup script installs its own
  Miniforge with Python 3.10 inside the project folder.

### 9.2 How the pipeline is put together

```
run_all.sh  (login node, one command)
   ├── sbatch smoke_test.slurm            1 GPU, ~25 min: 6 short runs (one per code path),
   │                                      real batch size, prints the time per run
   └── sbatch --array=0-19%4 train_array.slurm      waits for the smoke test (afterok);
          │                                          if the smoke test fails, the array is cancelled
          └── task k  (4 at a time, Slurm starts the next one when a GPU frees up)
                ├── grid.py run --index k
                │      ├── (STAGE_LOCAL on) copy data to the node's /tmp once per node
                │      └── clip.py <arguments of run k>  -> output/<run>/
                └── analyze.py   -> results/ refreshed after every finished run
```

What we took advantage of:

1. **Job array + throttle (`%4`)**: one submission covers all 20 runs, and Slurm keeps exactly 4 running (our
   QOS limit) and starts the next one in tier order. Nobody has to stay logged in.
2. **Dependency on the smoke test (`afterok` + `kill-on-invalid-dep`)**: no GPU hours are wasted if
   something is broken.
3. **8 data-loader workers per GPU**: uses all 8 CPUs we get per GPU for JPEG decoding + augmentation.
4. **Mixed precision + channels-last** on the V100s: about 4.7 iterations/s, ~2.7 min per epoch.
5. **Offline weights**: the setup script downloads ResNet-50 and DistilBERT once on the login node. The
   compute nodes then run with `HF_HUB_OFFLINE=1`, because they may not have internet.
6. **RAM-disk data copy (`STAGE_LOCAL`)**: with 4 jobs reading 100k small JPEGs per epoch from network
   storage, epoch 0 dropped to ~0.7 it/s. With `touch STAGE_LOCAL`, the first task on a node extracts the
   archives into `/tmp` (took 0.8 min). The other tasks on that node reuse the copy, and the last task
   tries to delete it at the end. After that, data-wait was ~1%.
7. **Restartable**: resume checkpoints every 3 epochs and finished runs are skipped, so running
   `run_all.sh` again only does missing work.

**Measured cost:** ~1.5 h per run (training + evaluation) on a V100. 20 runs with 4 in parallel take about
7.5 h of wall-clock time (for us it was ~10 h because of the restart in §9.3).

### 9.3 Things that went wrong (and the fix), in case it happens again

| Problem | Fix |
|---|---|
| `torch==2.0.1+cu118` not found | The login node has Python 3.6. `00_setup_env.sh` now installs Miniforge + Python 3.10. |
| `gdown: command not found` | It comes with the environment; run `00_setup_env.sh` first. |
| Ctrl+C during data extraction | Delete the half-extracted folders and run `01_download_data.sh` again (it skips the downloads). |
| Runs slow (0.7 it/s, all 4 identical) | Network storage. `touch STAGE_LOCAL` (data copied to the node's RAM disk). |
| Tasks 8–19 crashed with `IndexError` | Slurm's `--export` splits at commas, so `TIERS=1,2,3` became `1`. Now passed as `TIERS_PLUS=1+2+3`. |
| Push rejected "fetch first" | The GitHub repo was created with a README. Since it was empty, force-push once. |

---

## 10. How to reproduce (commands)

All commands run from the project folder on the **Olympus login node**:

```bash
cd /mnt/shared-scratch/Hu_J/anindyakchoudhury/coursework/CSCE633/clip633
```

### 10.1 One-time setup

```bash
tmux new -s clip                      # so setup survives if MobaXterm disconnects (reattach: tmux attach -t clip)
bash scripts/00_setup_env.sh          # Miniforge + Python 3.10 env + packages + pretrained weights (~15 min)
bash scripts/01_download_data.sh      # ~11 GB course data; do NOT press Ctrl+C, wait for "DATA READY"
bash scripts/check_setup.sh           # check partition / QOS / env / data; fix scripts/config.sh if needed
```

### 10.2 Run everything

```bash
touch STAGE_LOCAL                     # train from the node's RAM disk (recommended)
bash scripts/run_all.sh               # smoke test, then all 20 runs, 4 at a time
```

After `run_all.sh` prints the job IDs you can close MobaXterm. The jobs keep running on the cluster.

Variations:

```bash
bash scripts/run_all.sh --skip-smoke                  # smoke test already passed
TIERS=1 bash scripts/run_all.sh                       # only the 8 required runs
ARRAY=8-19 bash scripts/run_all.sh --skip-smoke       # only some runs (grid indices)
ARRAY=12 bash scripts/run_all.sh --skip-smoke         # a single run (here: isogclr_rho3)
DRY_RUN=1 bash scripts/run_all.sh                     # print the sbatch commands, submit nothing
```

To **rerun** a run that already finished, delete its folder first (`rm -rf output/<run>`). Otherwise it is
skipped.

### 10.3 Watch it

```bash
squeue -u $USER                                   # what is running / waiting
bash scripts/status.sh                            # epoch, latest and best score of every run
tail -f logs/grid_<jobid>_<task>.out              # live log of one run (Ctrl+C only stops watching)
grep -h "data-wait" logs/grid_*.out | tail -4     # speed + how long the GPU waits for data
```

### 10.4 Results

```bash
bash scripts/analyze_now.sh           # refresh tables, figures, summary (also runs automatically)
bash scripts/package_results.sh       # results_bundle_<date>.tar.gz to download with MobaXterm
```

### 10.5 Check the submitted model

This reloads `results/submission/best_model.pth` the same way the official evaluation does, and evaluates
it on the full validation sets (should give 14.90 / 10.76 / 28.12):

```bash
source scripts/config.sh
sbatch $(sbatch_common) -t 00:40:00 -J verify -o logs/verify_%j.out --wrap \
 "source scripts/env.sh && python bimodal_exps/clip.py --data_path $DATA_ROOT/datasets \
  --ann_path $DATA_ROOT/clip_train --init_model --ita_type sogclr --evaluate \
  --checkpoint results/submission/best_model.pth --zs_dataset imagenet \
  --zs_datafolder $DATA_ROOT/datasets/imagenet/val --output_dir output/_verify"
```

### 10.6 Without a GPU (laptop / teammate)

```bash
pip install torch torchvision timm transformers pandas matplotlib opencv-python-headless
python tests/make_fake_data.py --out /tmp/fake633         # fake data, same layout as the real data
PYTHONPATH=bimodal_exps python tests/test_units.py         # unit tests (~1 min)
bash tests/run_cpu_pipeline.sh                             # whole pipeline on CPU (~15 min, numbers meaningless)
python analysis/analyze.py --out_root output --results results   # re-plot from downloaded logs
```

To re-plot from the downloaded bundle, put the runs' log files in `output/<run>/` (they are also copied to
`results/raw_logs/<run>/`), then run the last command.

### 10.7 Run one experiment by hand (on a GPU node)

```bash
python experiments/grid.py cmd --index 12          # prints the full clip.py command of run 12
python experiments/grid.py run --index 12          # runs it
```

---

## 11. Where the outputs are

**Per run** (`output/<run>/`, on scratch, not in git):

| File | Content |
|---|---|
| `args.json` | every argument of the run |
| `run_info.json` | node, GPU, torch version, Slurm job ID |
| `iter_log.jsonl` | loss, lr, τ, data-wait every 50 iterations |
| `train_log.jsonl` | per epoch: mean loss, time, γ, data-wait |
| `eval_log.jsonl` | every 3 epochs: R@1/5/10, zero-shot top-1/3/5/10, score, for raw and EMA weights |
| `final_metrics.json` | final full-validation numbers of the selected checkpoint (+ the other candidates) |
| `checkpoint_best.pth` | selected weights (`{'model': state_dict}`, encoders + heads only, ~350 MB) |
| `tau_final.npz` | learned per-sample temperatures (iSogCLR only) |

**Summary** (`results/`, in git):

| File | Content |
|---|---|
| `summary.md` | best run, gain over the baseline, ranking, list of figures |
| `tables/all_runs.*` | every run with all three metrics, selected epoch, hours, GPU |
| `tables/loss_comparison.*`, `optimizer_by_loss.*`, `ablations.*`, `ema_vs_raw.*`, `seeds.*` | the tables for the report (`.tex` can be pasted into LaTeX) |
| `figures/fig1 … fig10` | loss curves, optimizer panels, training loss, ablation bars, γ study, score vs time, τ histograms, EMA gain, metric components, τ during training |
| `submission/model_info.json`, `EVAL_COMMAND.txt` | which run was selected and how to evaluate it |
| `raw_logs/<run>/` | copies of all the small log files |

**Model selection.** Every 3 epochs, both the raw and the EMA weights are evaluated (COCO 5k + 5k ImageNet
images). At the end of a run, three candidates are re-evaluated on the **full** validation sets in fp32:
the best so far, the last raw weights and the last EMA weights. The best of these becomes
`checkpoint_best.pth`. `analyze.py` then copies the best run overall to `results/submission/best_model.pth`.
Only the validation sets are used, as the project asks.

---

## 12. Limitations and honest notes

- Most settings have **one seed**. Seed-to-seed differences were 0.1–0.6 points, so gaps smaller than that
  should not be over-read. That includes `isogclr_rho3` vs `proposed_isogclr` (17.93 vs 17.35/17.47).
- **ρ = 3 and the τ step size 3e-4 were chosen from the analysis in §4.5, not tuned.** A small sweep might
  do better.
- **The SGD and RMSProp learning rates were not tuned** (standard values). The RMSProp result says more
  about this learning rate than about RMSProp in general.
- In-training evaluation uses a 5k-image ImageNet subset (for speed). The final numbers use the full set.
  The two agree well (e.g. 15.17 on the subset vs 15.16 on the full set for `clip_adamw` at epoch 12).
- The official SogCLR and iSogCLR code differ in more than the temperatures, so "iSogCLR ρ = 8 vs SogCLR"
  is not a clean test of individual temperatures. "ρ = 3 vs ρ = 8" (same code) is.
- All numbers are validation numbers. The project's test sets are hidden.

---

## 13. Git notes

- Not in git (see `.gitignore`): `data/`, `output/`, `logs/`, `.miniforge3/`, `.cache/`, `*.pth`, `*.tar.gz`, `STAGE_LOCAL`.
- The trained model (`best_model.pth`, ~350 MB) is too big for git (limit 100 MB). It is attached to the
  GitHub **Release** `v1.0`.
- Olympus pushes over SSH on port 443: `eval "$(ssh-agent -s)" && ssh-add ~/.ssh/id_ed25519_github`, then
  `git push`. The remote must be the `git@github.com:...` address, not `https://`.
- Before every commit: `git status --short`.
