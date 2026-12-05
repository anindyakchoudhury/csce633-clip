**Ablations relative to the SogCLR+AdamW baseline**

| run | I2T_R1 | T2I_R1 | ZS_top1 | score | delta_vs_baseline | val | description |
|---|---|---|---|---|---|---|---|
| sogclr_adamw | 13.92 | 10.21 | 25.10 | 16.41 | 0.00 | full | Baseline: official SogCLR (GCL, gamma=0.8, tau=0.01) + AdamW |
| sogclr_gamma1 | 14.06 | 10.43 | 24.87 | 16.45 | 0.04 | full | SogCLR gamma=1 (NO moving average -> mini-batch estimate) |
| sogclr_gammacos | 14.66 | 10.39 | 24.99 | 16.68 | 0.27 | full | SogCLR gamma cosine 1.0->0.2 |
| sogclr_headlr10 | 15.82 | 10.42 | 23.28 | 16.51 | 0.10 | full | SogCLR + head LR x10 |
| sogclr_tau003 | 14.18 | 11.28 | 27.30 | 17.59 | 1.18 | full | SogCLR tau=0.03 (temperature sensitivity) |
| isogclr_rho3 | 14.90 | 10.76 | 28.12 | 17.93 | 1.52 | full | iSogCLR rho=3, tau step 3e-4 (active DRO constraint) |
| proposed_sogclr | 15.52 | 10.46 | 24.85 | 16.94 | 0.53 | full | PROPOSED-A: SogCLR + gamma cosine + head LR x10 (+EMA select) |
| proposed_isogclr | 14.48 | 10.69 | 26.88 | 17.35 | 0.94 | full | PROPOSED-B: iSogCLR rho=3 + gamma cosine + head LR x10 (+EMA select) |
