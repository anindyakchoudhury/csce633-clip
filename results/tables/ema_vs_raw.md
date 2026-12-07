**Best partial-validation score: raw vs EMA weights**

| run | best_partial_raw | best_partial_ema | ema_gain |
|---|---|---|---|
| sogclr_adamw | 16.28 | 16.31 | 0.03 |
| clip_adamw | 14.56 | 15.17 | 0.61 |
| isogclr_adamw | 17.18 | 17.24 | 0.06 |
| siglip_adamw | 15.34 | 15.72 | 0.38 |
| sogclr_rmsprop | 6.78 | 8.47 | 1.68 |
| clip_rmsprop | 12.04 | 14.14 | 2.10 |
| isogclr_rmsprop | 6.98 | 8.38 | 1.41 |
| sogclr_sgd | 14.54 | 14.53 | -0.00 |
| sogclr_gamma1 | 16.36 | 16.49 | 0.13 |
| sogclr_gammacos | 16.30 | 16.63 | 0.33 |
| sogclr_headlr10 | 15.49 | 16.25 | 0.75 |
| sogclr_tau003 | 17.10 | 17.56 | 0.46 |
| isogclr_rho3 | 17.77 | 17.76 | -0.01 |
| proposed_sogclr | 16.24 | 16.76 | 0.52 |
| proposed_isogclr | 17.04 | 17.15 | 0.10 |
| proposed_sogclr_s2 | 16.04 | 16.38 | 0.35 |
| proposed_isogclr_s2 | 17.45 | 17.45 | 0.01 |
| sogclr_adamw_s2 | 16.15 | 16.44 | 0.29 |
| sogclr_sqh | 15.04 | 16.33 | 1.30 |
| clip_adamw_fixedtau | 14.21 | 14.31 | 0.10 |
| fix_sogclr | 15.78 | 16.62 | 0.84 |
| fix_sogclr_gamma1 | 15.66 | 15.86 | 0.21 |
