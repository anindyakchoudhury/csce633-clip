**All runs (score = mean of I2T R@1, T2I R@1, ZS top-1; %)**

| run | tier | loss | optimizer | status | epochs_done | I2T_R1 | T2I_R1 | ZS_top1 | score | val | selected | best_partial_raw | best_partial_ema | train_hours | gpu | description |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sogclr_adamw | 1 | SogCLR | AdamW | done | 30 | 13.92 | 10.21 | 25.10 | 16.41 | full | ep30-raw | 16.28 | 16.31 | 1.56 | Tesla V100-SXM2-32GB | Baseline: official SogCLR (GCL, gamma=0.8, tau=0.01) + AdamW |
| clip_adamw | 1 | CLIP | AdamW | done | 30 | 13.64 | 9.50 | 22.34 | 15.16 | full | ep12-ema | 14.56 | 15.17 | 1.54 | Tesla V100-SXM2-32GB | CLIP mini-batch loss (learnable tau) + AdamW |
| isogclr_adamw | 1 | iSogCLR | AdamW | done | 30 | 14.42 | 10.98 | 26.25 | 17.22 | full | ep30-ema | 17.18 | 17.24 | 1.55 | Tesla V100-SXM2-32GB | iSogCLR (official rho=8) + AdamW |
| siglip_adamw | 1 | SigLIP | AdamW | done | 30 | 13.30 | 9.97 | 23.72 | 15.67 | full | ep12-ema | 15.34 | 15.72 | 1.56 | Tesla V100-SXM2-32GB | SigLIP pairwise logistic loss + AdamW |
| sogclr_rmsprop | 1 | SogCLR | RMSProp | done | 30 | 7.98 | 5.17 | 11.42 | 8.19 | full | ep3-ema | 6.78 | 8.47 | 1.52 | Tesla V100-SXM2-32GB | SogCLR + RMSProp |
| clip_rmsprop | 1 | CLIP | RMSProp | done | 30 | 12.48 | 9.50 | 19.79 | 13.92 | full | ep3-ema | 12.04 | 14.14 | 1.52 | Tesla V100-SXM2-32GB | CLIP + RMSProp |
| isogclr_rmsprop | 1 | iSogCLR | RMSProp | done | 30 | 8.34 | 5.05 | 11.58 | 8.32 | full | ep3-ema | 6.98 | 8.38 | 1.52 | Tesla V100-SXM2-32GB | iSogCLR + RMSProp |
| sogclr_sgd | 1 | SogCLR | SGD-Nesterov | done | 30 | 14.04 | 8.41 | 21.56 | 14.67 | full | ep30-ema | 14.54 | 14.53 | 1.53 | Tesla V100-SXM2-32GB | SogCLR + SGD-Nesterov (lr 0.01, clip 5) |
| sogclr_gamma1 | 2 | SogCLR | AdamW | done | 30 | 14.06 | 10.43 | 24.87 | 16.45 | full | ep30-ema | 16.36 | 16.49 | 1.56 | Tesla V100-SXM2-32GB | SogCLR gamma=1 (NO moving average -> mini-batch estimate) |
| sogclr_gammacos | 2 | SogCLR | AdamW | done | 30 | 14.66 | 10.39 | 24.99 | 16.68 | full | ep9-ema | 16.30 | 16.63 | 1.55 | Tesla V100-SXM2-32GB | SogCLR gamma cosine 1.0->0.2 |
| sogclr_headlr10 | 2 | SogCLR | AdamW | done | 30 | 15.82 | 10.42 | 23.28 | 16.51 | full | ep9-ema | 15.49 | 16.25 | 1.54 | Tesla V100-SXM2-32GB | SogCLR + head LR x10 |
| sogclr_tau003 | 2 | SogCLR | AdamW | done | 30 | 14.18 | 11.28 | 27.30 | 17.59 | full | ep12-ema | 17.10 | 17.56 | 1.56 | Tesla V100-SXM2-32GB | SogCLR tau=0.03 (temperature sensitivity) |
| isogclr_rho3 | 2 | iSogCLR | AdamW | done | 30 | 14.90 | 10.76 | 28.12 | 17.93 | full | ep24-raw | 17.77 | 17.76 | 1.55 | Tesla V100-SXM2-32GB | iSogCLR rho=3, tau step 3e-4 (active DRO constraint) |
| proposed_sogclr | 2 | SogCLR | AdamW | done | 30 | 15.52 | 10.46 | 24.85 | 16.94 | full | ep12-ema | 16.24 | 16.76 | 1.55 | Tesla V100-SXM2-32GB | PROPOSED-A: SogCLR + gamma cosine + head LR x10 (+EMA select) |
| proposed_isogclr | 2 | iSogCLR | AdamW | done | 30 | 14.48 | 10.69 | 26.88 | 17.35 | full | ep30-ema | 17.04 | 17.15 | 1.55 | Tesla V100-SXM2-32GB | PROPOSED-B: iSogCLR rho=3 + gamma cosine + head LR x10 (+EMA select) |
| proposed_sogclr_s2 | 3 | SogCLR | AdamW | done | 30 | 14.78 | 10.41 | 23.94 | 16.38 | full | ep12-ema | 16.04 | 16.38 | 1.55 | Tesla V100-SXM2-32GB | PROPOSED-A, seed 2 |
| proposed_isogclr_s2 | 3 | iSogCLR | AdamW | done | 30 | 15.12 | 10.61 | 26.69 | 17.47 | full | ep30-raw | 17.45 | 17.45 | 1.56 | Tesla V100-SXM2-32GB | PROPOSED-B, seed 2 |
| sogclr_adamw_s2 | 3 | SogCLR | AdamW | done | 30 | 14.58 | 10.75 | 24.48 | 16.60 | full | ep12-ema | 16.15 | 16.44 | 1.56 | Tesla V100-SXM2-32GB | Baseline, seed 2 |
| sogclr_sqh | 3 | SogCLR-SQH | AdamW | done | 30 | 15.46 | 9.94 | 23.69 | 16.36 | full | ep9-ema | 15.04 | 16.33 | 1.56 | Tesla V100-SXM2-32GB | SogCLR with squared-hinge surrogate (SVM-style), c=1 |
| clip_adamw_fixedtau | 3 | CLIP (fixed tau) | AdamW | done | 30 | 12.32 | 9.33 | 21.49 | 14.38 | full | ep30-ema | 14.21 | 14.31 | 1.55 | Tesla V100-SXM2-32GB | CLIP loss with FIXED tau=0.01 |
| fix_sogclr | 4 | SogCLR | AdamW | done | 30 | 15.00 | 10.92 | 24.35 | 16.76 | full | ep12-ema | 15.78 | 16.62 | 1.74 | Tesla V100-SXM2-32GB | SogCLR baseline with eps applied in the original scale (full 30 epochs) |
| fix_sogclr_gamma1 | 4 | SogCLR | AdamW | done | 30 | 12.76 | 10.28 | 24.79 | 15.94 | full | ep15-ema | 15.66 | 15.86 | 1.61 | Tesla V100-SXM2-32GB | Fixed-eps SogCLR with gamma=1 (no moving average) |
