# KinetiFlow-CP evaluation metrics

Results aggregate 30 randomized, leakage-safe day/lot assignments. Values are means; see `metrics.csv` for every run and standard deviations.

## Primary clean-test comparison

| model | conformal | rmse_dn | mae_dn | coverage | mean_width_dn | abstention_rate | selective_diagnostic_accuracy | decided_by_60_rate | n_runs | n_success | n_failed | n_below_target | n_low_ess_warning | n_infinite_interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| graybox | SCP | 5.5142 | 4.6423 | 0.9237 | 20.3045 | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| physics_only | SCP | 7.0079 | 5.6044 | 0.9148 | 26.0727 | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 13.0000 | 0.0000 | 0.0000 |
| residual_only | SCP | 5.7745 | 4.8873 | 0.9237 | 21.8356 | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 10.0000 | 0.0000 | 0.0000 |
| tcn | SCP | 4.2069 | 3.4024 | 0.9326 | 17.5829 | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 8.0000 | 0.0000 | 0.0000 |
| graybox_wr | WR-CP | 5.6339 | 4.7089 | 0.9252 | inf | 1.0000 | — | 0.0000 | 30.0000 | 30.0000 | 0.0000 | 11.0000 | 21.0000 | 23.0000 |
| tcn_wr | WR-CP | 3.8157 | 3.0981 | 0.9244 | inf | 0.9689 | 1.0000 | 0.0385 | 30.0000 | 30.0000 | 0.0000 | 8.0000 | 21.0000 | 23.0000 |

## Clean-to-OOD coverage drop

| model | conformal | coverage_drop_mean | coverage_drop_sd | n_paired | n_failed | n_missing |
| --- | --- | --- | --- | --- | --- | --- |
| graybox | IW-CP | -0.0681 | 0.0680 | 30 | 0 | 0 |
| graybox | SCP | 0.0600 | 0.1233 | 30 | 0 | 0 |
| graybox_wr | SCP | 0.0411 | 0.1150 | 30 | 0 | 0 |
| graybox_wr | WR-CP | -0.0748 | 0.0694 | 30 | 0 | 0 |
| physics_only | IW-CP | -0.1074 | 0.0805 | 30 | 0 | 0 |
| physics_only | SCP | 0.0837 | 0.1111 | 30 | 0 | 0 |
| residual_only | IW-CP | -0.0859 | 0.0942 | 30 | 0 | 0 |
| residual_only | SCP | 0.0467 | 0.1264 | 30 | 0 | 0 |
| tcn | IW-CP | -0.0837 | 0.0967 | 30 | 0 | 0 |
| tcn | SCP | 0.5237 | 0.3323 | 30 | 0 | 0 |
| tcn_wr | SCP | 0.5859 | 0.3422 | 30 | 0 | 0 |
| tcn_wr | WR-CP | -0.0756 | 0.0896 | 30 | 0 | 0 |

## Validity note

Clopper-Pearson intervals here are exact for trace-level binomial counts but are descriptive, not cluster-robust inference: held-out traces come from only three day/lot groups, the 30 assignments reuse the same 20 groups, and the OOD cohort is reused. SCP's theorem requires exchangeability; grouped day/lot effects do not establish it. WR-CP uses an independent unlabeled target-reference pool and never reads final test outcomes; its claim is limited to its overlap assumptions, and ESS is reported for every run.

## Failure rows (unfiltered)

No failed rows.

## Evaluation-only concentration diagnostic failures

No concentration diagnostic failures.
