# PREREGISTRATION: LENS (Localized Evidence for Small-Area AI Edits)

**Project:** Evidence Dilution in AI-Edited Photographs: Training-Free Local Forensic Cues for Detecting and Localizing Small-Area Generative Edits  
**Authors:** Ali Sher Haidari (23-CP-83), Aqib Ali (23-CP-47) — Department of Computer Engineering, UET Taxila  
**Seeds:** `[42, 123, 2026]`  
**Resolution Policy:** Native or center-padded/cropped 512x512 without 224x224 downsampling.

## Pre-Registered Hypotheses & Falsification Criteria

| ID | Formal Statement | Primary Endpoint & Test | Disconfirming Outcome |
|---|---|---|---|
| **H1 (Dilution)** | For fixed patch features, Top-k mean pooling yields significantly higher AUROC than global mean pooling in `<=5%` edit bins, with the AUROC gap shrinking monotonically as edit area grows. | AUROC & TPR@1%FPR across 6 area bins; paired DeLong test + Holm-Bonferroni correction. | Flat AUROC gap across mask-area bins rejects signal dilution in favor of cue absence. |
| **H2 (Presence)** | At least one training-free local cue (`C1`–`C4`) achieves AUROC substantially above `0.50` in the `0-5%` mask-area regime where global baselines collapse near chance. | Stratified AUROC with 1,000-sample bootstrap 95% CI in `0-1%`, `1-2.5%`, `2.5-5%`. | All channels sit near `0.50` below 5% edit area. |
| **H3 (Complementarity)** | Orthogonal cues (`NPR`, `DCT/Haar`, `SRM noise`, `VAE prior`) fail under distinct generators and degradations; multi-cue fusion outperforms every single cue beyond bootstrap CI width. | Channel-drop ablation matrix across cues x generators x degradations. | Single cue dominates every generator and degradation stratum. |
| **H4 (Sparsity Triage)** | Spatial sparsity metrics (Gini coefficient, top-1% energy fraction) of the anomaly map separate localized AI edits from fully AI-generated images. | 4-class Balanced Accuracy & per-class F1 (`Unaltered`, `Fully AI-Generated`, `AI-Edited`, `Traditionally Edited`). | Sparsity features yield zero balanced-accuracy gain over global scores. |
| **H5 (Reliability)** | Quality-conditioned (Mondrian) conformal calibration yields lower AURC than unconditional calibration on degraded inputs while maintaining target empirical coverage (`1 - alpha = 0.95`). | ECE, Brier Score, AURC, Coverage@5%Risk on calibration/test splits. | Covariate conditioning fails to improve risk-coverage over standard temperature scaling. |

## Split & Leakage Rules
1. All train / calibration / test splits are grouped strictly by `source_image_id`.
2. Patch scorer training excludes boundary ring `dilate(M, r) XOR erode(M, r)` (`r=8` default) so classifiers cannot exploit paste boundaries.
3. No threshold `tau`, temperature `T`, conformal quantile, or `topk_alpha` is ever tuned on the test split.
