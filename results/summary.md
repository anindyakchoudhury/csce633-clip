# CSCE 633 CLIP project - results summary (auto-generated)

Runs: **22 finished**, 0 running, 0 pending (of 22 in the grid).

Score = mean(I2T R@1, T2I R@1, ImageNet zero-shot top-1) on the validation sets, in %. 'full' = final fp32 evaluation on the full validation sets; 'partial' = in-training evaluation (ImageNet subset), for unfinished runs.

**Best run: `isogclr_rho3`** - iSogCLR rho=3, tau step 3e-4 (active DRO constraint)

Full validation: I2T R@1 **14.90**, T2I R@1 **10.76**, ZS top-1 **28.12** -> score **17.93** (+1.52 points vs baseline 16.41). Selected: epoch 24, raw weights.

## Ranking

| run | status | I2T_R1 | T2I_R1 | ZS_top1 | score | val | selected |
|---|---|---|---|---|---|---|---|
| isogclr_rho3 | done | 14.90 | 10.76 | 28.12 | 17.93 | full | ep24-raw |
| sogclr_tau003 | done | 14.18 | 11.28 | 27.30 | 17.59 | full | ep12-ema |
| proposed_isogclr_s2 | done | 15.12 | 10.61 | 26.69 | 17.47 | full | ep30-raw |
| proposed_isogclr | done | 14.48 | 10.69 | 26.88 | 17.35 | full | ep30-ema |
| isogclr_adamw | done | 14.42 | 10.98 | 26.25 | 17.22 | full | ep30-ema |
| proposed_sogclr | done | 15.52 | 10.46 | 24.85 | 16.94 | full | ep12-ema |
| fix_sogclr | done | 15.00 | 10.92 | 24.35 | 16.76 | full | ep12-ema |
| sogclr_gammacos | done | 14.66 | 10.39 | 24.99 | 16.68 | full | ep9-ema |
| sogclr_adamw_s2 | done | 14.58 | 10.75 | 24.48 | 16.60 | full | ep12-ema |
| sogclr_headlr10 | done | 15.82 | 10.42 | 23.28 | 16.51 | full | ep9-ema |
| sogclr_gamma1 | done | 14.06 | 10.43 | 24.87 | 16.45 | full | ep30-ema |
| sogclr_adamw | done | 13.92 | 10.21 | 25.10 | 16.41 | full | ep30-raw |
| proposed_sogclr_s2 | done | 14.78 | 10.41 | 23.94 | 16.38 | full | ep12-ema |
| sogclr_sqh | done | 15.46 | 9.94 | 23.69 | 16.36 | full | ep9-ema |
| fix_sogclr_gamma1 | done | 12.76 | 10.28 | 24.79 | 15.94 | full | ep15-ema |
| siglip_adamw | done | 13.30 | 9.97 | 23.72 | 15.67 | full | ep12-ema |
| clip_adamw | done | 13.64 | 9.50 | 22.34 | 15.16 | full | ep12-ema |
| sogclr_sgd | done | 14.04 | 8.41 | 21.56 | 14.67 | full | ep30-ema |
| clip_adamw_fixedtau | done | 12.32 | 9.33 | 21.49 | 14.38 | full | ep30-ema |
| clip_rmsprop | done | 12.48 | 9.50 | 19.79 | 13.92 | full | ep3-ema |
| isogclr_rmsprop | done | 8.34 | 5.05 | 11.58 | 8.32 | full | ep3-ema |
| sogclr_rmsprop | done | 7.98 | 5.17 | 11.42 | 8.19 | full | ep3-ema |

## Figures

- `figures/fig1_loss_comparison_curves.png` - Validation curves of the four loss functions (AdamW, raw weights).
- `figures/fig2_optimizer_comparison.png` - Optimizer comparison for each loss (validation score vs epoch).
- `figures/fig3_training_loss.png` - Training loss (smoothed) per loss function; colours = optimizer.
- `figures/fig4_ablations.png` - Change of the validation score of each variant relative to the SogCLR baseline.
- `figures/fig5_gamma_study.png` - SogCLR with different moving-average parameters gamma.
- `figures/fig6_score_vs_time.png` - Validation score against wall-clock time.
- `figures/fig7_isogclr_temperatures.png` - Distribution of learned individual temperatures (iSogCLR).
- `figures/fig8_ema_vs_raw.png` - Score gain of the EMA (weight-averaged) model over the raw weights, per run.
- `figures/fig9_metric_components.png` - I2T R@1, T2I R@1 and zero-shot top-1 of the best runs.
- `figures/fig10_temperature_trajectory.png` - Average (learned) temperature during training.

## Tables

See `tables/` (.csv for data, .md to read, .tex to paste into the LaTeX report).
