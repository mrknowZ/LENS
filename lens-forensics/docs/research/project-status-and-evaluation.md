# LENS research status and evaluation

13 December 2026

## Current phase

We are in baseline evaluation and feasibility testing. The MaskCLIP and
JPEG/resizing comparison is now complete. See the [updated comparison](maskclip-robustness-findings.md)
and [full LENS robustness findings](lens-robustness-findings.md).
On 159 official-test-origin images, MaskCLIP achieved 0.980 AUROC versus 0.896
for LENS. Training budgets differ, and these results remain exploratory.

The 5,000-image OpenSDID
subset is split into 3,500 training, 750 validation and 750 test images, grouped
by original source. Source overlap checks passed. The existing test set has
already been examined, so subsequent experiments on it are exploratory.
The encoders are frozen. Linear classifiers and fusion combine their scores.

The 250 vehicle and 250 face-swap candidates have been scored but lack verified
matched originals and changed-region masks. They do not establish small plate
or face-edit performance. The existing small-edit test has 144 manipulated
images covering 1–5% and 292 genuine negatives. Below-1% claims are untested.

## Baselines and current model

The evaluated baseline is C2, an 8×8 patch frequency detector using DCT and Haar
features and a learned patch scorer, aggregated to an image score. CLIP-only
and DINOv2-only probes are additional internal comparisons in outputs/gpu5000.
The active fusion uses 70% C2, 20% CLIP and 10% DINOv2. It is not a reproduction
of MaskCLIP or another published detector.

| Method | Overall AUROC | AUROC for 1–5% edits vs genuine | Small-edit recall | False alarms |
|---|---:|---:|---:|---:|
| C2 | 0.8803 | 0.8636 | 31/144, 21.5% | 15/292, 5.1% |
| Existing fusion | 0.9173 | 0.8858 | 46/144, 31.9% | 12/292, 4.1% |
| Retrained score fusion | 0.9145 | 0.8813 | 39/144, 27.1% | 10/292, 3.4% |

Thresholds in this table target at most 5% validation false alarms. Actual test
false alarms can differ. The previous GUI used the validation Youden threshold
0.5312879707 for fusion. At that setting it produced 69/292 false alarms and
121/144 small-edit detections. The current comparison GUI uses thresholds from
the same 161-image clean calibration subset for both models, with LENS at
0.6230074538 and MaskCLIP at 0.7273687124. These match the primary 159-image
presentation comparison, which uses a different calibration policy from the
earlier 750-image table above. A displayed score of 0.8 is not an 80% chance
of manipulation. Moving the threshold changes sensitivity and false alarms.

## Relevant published work

| Work | Relevant method | Relationship to LENS |
|---|---|---|
| [OpenSDI / MaskCLIP, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_OpenSDI_Spotting_Diffusion-Generated_Images_in_the_Open_World_CVPR_2025_paper.pdf) | CLIP and MAE with prompting, attention and segmentation decoder | Closest proposed external baseline on the dataset family we use. LENS uses native frequency evidence and frozen CLIP/DINO probes instead. |
| [TruFor, CVPR 2023](https://github.com/grip-unina/TruFor) | RGB and learned noise-sensitive fingerprints with detection, localization and confidence outputs | Useful general image-forensics comparison. LENS currently lacks validated pixel localization and confidence calibration. |
| [X-Edit, CVPR Workshops 2025](https://openaccess.thecvf.com/content/CVPR2025W/XAI4CV/papers/Bazyleva_X-Edit_Detecting_and_Localizing_Edits_in_Images_Altered_by_Text-Guided_CVPRW_2025_paper.pdf) | Diffusion inversion features and a segmentation network for text-guided edits | Shows that localized diffusion edits already have dedicated research. LENS avoids diffusion inversion in its current detector. |
| [Face X-Ray, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Li_Face_X-Ray_for_More_General_Face_Forgery_Detection_CVPR_2020_paper.pdf) | Facial blending-boundary detection | Face-specific reference. LENS currently evaluates general image edits, without a dedicated face-swap benchmark. |
| [Revisiting Tampered Scene Text Detection, AAAI 2025](https://github.com/qcf-568/OSTF) | Open-set detection of manipulated scene text | Reference for plate characters and unfamiliar editing methods, although general scene text is not a plate benchmark. |

These are literature comparisons. Their published scores use different tasks,
splits and metrics. The released MaskCLIP checkpoint has now been evaluated on
our exact test images, with official-training-origin examples excluded from
the primary comparison. TruFor remains a possible additional baseline.
Further claims need a fresh independent test set with an explicit training-data
policy and an audit of released checkpoints' training exposure.

The current contribution is an evaluated combination of frequency evidence and
frozen visual encoders, with analysis of small-edit sensitivity at constrained
false alarms. Its novelty remains to be established. Object-specific,
below-1% localization is a proposed extension. Neither state-of-the-art
performance nor verified plate-edit capability has been demonstrated.

## How an uploaded camera photograph is screened

The system processes the single uploaded image. C2 measures patch frequency
patterns, while CLIP and DINOv2 yield visual embeddings. Trained classifiers
convert those features to three branch scores, which are weighted and compared
with a validation-selected threshold. The model does not compare against an
original stored photograph. It does not use EXIF availability as an authenticity
rule. Camera processing, denoising, sharpening, compression and resizing may
change the cues and trigger false alarms. An edited image can also score low.

Use the decision wording "below threshold" or "review recommended".
Establishing camera-photo reliability requires a labeled test collection from
different cameras and phones, kept separate by device/source and tested under
ordinary export and recompression. Camera provenance can provide complementary
evidence but is outside this detector's validated claims.

## Evidence required for a strong paper

1. Primary endpoint is recall for edits below 1% at a threshold chosen for at
   most 5% validation false positives. Report actual test false-positive counts,
   recall and uncertainty. Set targets before the new independent test.
2. Report AUROC and precision-recall AUC, plus precision, recall, F1 and
   specificity at that locked threshold. Precision depends on class prevalence.
   AUROC alone does not establish practical usefulness.
3. Use paired source-bootstrap confidence intervals for model differences.
   Require a credible improvement over the chosen baseline at comparable
   false alarms. Include variability across training seeds when fitting models.
4. Report separate edit-area bins, camera/phone negatives, JPEG/resizing tests
   and unseen editing models. Avoid treating all faces as fake and all cars as real.
5. Report pixel IoU and pixel F1 only when verified masks and a locked map
   threshold exist. The current diagnostic C2 heatmap is not validated segmentation.
6. Measure inference latency and GPU memory on named hardware. If presenting
   probabilities, validate calibration with reliability plots, Brier score and ECE.

There is no universal passing score. The present 31.9% small-edit recall at
4.1% test false alarms is a useful baseline but leaves most small edits missed.
A target such as 80% recall at at most 5% false alarms could be a proposed
engineering goal, not an achieved result or a universal publication requirement.

## GUI walkthrough

Run start-demo.cmd or visit http://127.0.0.1:8520 while the server is running.
Upload, drag or paste an image and choose Compare both models. After processing,
paired stages show model input preparation, actual features, diagnostic maps,
and decisions. LENS displays 36 C2 feature averages, 768-dimensional CLIP and
DINOv2 embeddings, and weighted score contributions. MaskCLIP displays its
512-pixel resized input, 224-pixel CLIP input, selected layer norms, projected
768-dimensional embedding, real/fake similarity logits, softmax scores and
mask-decoder output. Both maps are diagnostic. Neither is validated localization
for this experiment. Timings and a common image identifier are included.
The figures appear after processing finishes.

The explanation preserves the previous scores. Regression tests check LENS
score parity, MaskCLIP parity with saved baseline predictions, C2 padding,
shared input identifiers, fixed comparison thresholds and valid previews. Three
backend checks passed, including unavailable-model HTTP 503 handling. A local
HTTP upload returned both models, and a JavaScript rendering test passed with
the real response. Invalid-image HTTP 400 handling also passed.

A dedicated local-demo Chrome window was opened for visual verification.
The upload completed and the browser displayed both decisions and all four
paired stages. Initial screenshot access to an unrelated browser window was
rejected, so the check used only the dedicated local-demo window.
