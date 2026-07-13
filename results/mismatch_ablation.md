# Synthetic mismatch ablation

Day/lot effects are disabled here to isolate planted mismatch magnitude. Values are held-out I(900 s) endpoint RMSE in DN.

| mechanism | mismatch_scale | graybox | physics_only | residual_only |
| --- | --- | --- | --- | --- |
| combined | 0.0000 | 6.9138 | 13.2905 | 7.5316 |
| combined | 0.2500 | 6.9198 | 13.3109 | 7.5397 |
| combined | 0.5000 | 6.9274 | 13.3314 | 7.5486 |
| combined | 1.0000 | 6.9875 | 13.3784 | 7.5987 |
| combined | 2.0000 | 7.0140 | 13.4604 | 7.6308 |
| supply | 1.0000 | 11.0815 | 18.7797 | 11.6438 |

This validates pipeline behavior only. A residual advantage on a perturbation chosen by the simulator author is not evidence that commercial hCG strips contain that perturbation.

## Failure rows (unfiltered)

No failed rows.
