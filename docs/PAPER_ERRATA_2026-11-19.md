# Errata: "KinetiFlow: Physics-Guided, Uncertainty-Aware Forecasting for Smartphone-Read Lateral Flow Assays" (13 October 2026)

Prepared 19 Nov 2026. Affects only the commercial-cassette (buffer blank) results; every
simulation result is unchanged.

**Cause.** In 17 saved analyses (16 cassettes) the application time had been added to the
endpoint setting, and in 16 of them also to the early-window setting, although the software
already counts both from application.
The endpoint windows therefore differed between recordings (20:00–20:10, 19:55–20:05 or
20:05–20:15 after application) instead of being one common window. The paper's equation (3)
also states t_e = 1205 s, which contradicts its own "±5 s of 20 minutes".

**Agreed convention.** The endpoint is 20:00 after application, with the ±5 s window centred on
it (1195–1205 s after application). The early window is the first 60 s after application.
A "full recording" is one that covers the whole endpoint window.

Recomputed values and per-run details: [`recheck_apptime/CORRECTIONS.md`](recheck_apptime/CORRECTIONS.md).
How the recomputation was checked: [`recheck_apptime/README.md`](recheck_apptime/README.md).

| # | Where | Old text | New text | Reason |
|---|---|---|---|---|
| 1 | §3.3, Eq. (3) | "Ŝ_end = mean over \|t − t_e\| ≤ 5 s of S(t), t_e = **1205 s**." | "Ŝ_end = mean over \|t − t_e\| ≤ 5 s of S(t), t_e = **1200 s**." | Error in the paper: "±5 s of 20 minutes" means a window of 1195–1205 s, so t_e = 1200 s. The software centres the window on t_e. |
| 2 | §5.3 | "all recordings were evaluated with one common endpoint window (**1200 to 1210 s** after the start mark)" | "all recordings were evaluated with one common endpoint window (**1195 to 1205 s** after the start mark)" | Agreed convention. As originally analysed the windows were not common: 1200–1210 s for KF-004/006/008, 1195–1205 s for KF-009, 1205–1215 s for KF-010. All are now 1195–1205 s. |
| 3 | §6.5 | "On these buffer blanks the 20-minute test-line contrast was **0.14 to 1.93 DN** and the control line **6.8 to 19.9 DN**, giving a preliminary limit of blank of **2.2 DN (five full recordings)**." | "On these buffer blanks the 20-minute test-line contrast was **−6.63 to 1.91 DN** and the control line **6.8 to 20.0 DN**, giving a preliminary limit of blank of **4.9 DN (six full recordings, i.e. recordings covering the whole endpoint window)**. Without KF-007 (test region 6.6 DN lighter than the membrane background; 492 of 1,212 frames rejected for grey-reference drift), the test contrast was 0.13 to 1.91 DN and the limit of blank 2.2 DN." | Corrected windows. KF-007 stopped at 20:06 after application, so it missed the old 20:00–20:10 window but covers the corrected 19:55–20:05 window. It is included because it meets the definition; the value without it is a sensitivity number. Limit of blank = mean + 1.645 SD: 4.916 DN (six), 2.174 DN (five, as published and corrected alike). |
| 4 | §6.5 | "This transient was about **60 to 500 times** stronger than the same cassette's 20-minute signal." | "This transient was about **60 to 570 times** stronger than the same cassette's 20-minute signal." | KF-004's 20-minute test contrast changed from 0.142 to 0.127 DN, so its ratio is 572 instead of 508. KF-006: 161 → 174; KF-008: 60; KF-009: 97 (unchanged). |
| 5 | Abstract | "a conjugate peak approximately **60-500 times** greater than the final blank" | "a conjugate peak approximately **60–570 times** greater than the final blank" | As item 4. |
| 6 | Highlights (last bullet) | "a conjugate front up to about **500 times** stronger than the final blank signal" | "a conjugate front up to about **570 times** stronger than the final blank signal" | As item 4. |
| 7 | Figure 6(a) and 6(c) | Band "20-minute level of blank cassettes" and the 20-minute levels in (c) drawn from the old windows | Redraw with the corrected values: KF-004 0.127, KF-006 0.454, KF-008 1.487, KF-009 0.861 DN; the blank band must use the six full recordings (or state that it shows the sensitivity set without KF-007) | The code that drew Figure 6 is not in the repository, so the figure has not been regenerated. |

**Checked, no change needed**

- Frame-to-frame noise (abstract and §6.5: 0.07–0.10 DN test, 0.09–0.15 DN control). The code
  that computed it is not in the repository. The only definition found that reproduces both
  ranges (SD of successive differences ÷ √2 over 600–1200 s after application) does not use
  the endpoint window, so the numbers are very likely unaffected.
- Front peaks (63 to 100 DN), the lag to the control trough (5 to 10 s, median 8.5 s) and the
  front-aligned curves in Figure 6(a, b): these do not use the endpoint or early-window settings.
- §5.3 definition of the limit of blank (mean + 1.645 SD of the 20-minute test contrast): unchanged;
  only its inputs changed.
- "Plateaus drifted by less than 0.2 DN per minute" (§6.5): not recomputed; the method is not in
  the repository.
- No simulation number, table or figure is affected.
