# MaskCLIP and robustness comparison

The released MaskCLIP classifier outperformed the current LENS fusion on the primary subset. Its clean-image AUROC was 0.980 versus 0.896, and it detected 22/28 small edits versus 4/28. These findings support using MaskCLIP as the stronger baseline for further work.

Resizing strongly destabilized LENS thresholds. MaskCLIP maintained stronger ranking and lower false alarms under resizing. JPEG quality 90 increased MaskCLIP false alarms to 13/48 (27.1%), despite its high AUROC. Neither model can be described as uniformly reliable under all tested transformations.

## Protocol

Use official OpenSDI MaskCLIP checkpoint "MaskCLIP_sd15_20241108_09_14_22.pth".
All models use thresholds targeting at most 5% false positives on the same 161 clean validation images originating in the official test dataset. Thresholds remain fixed under degradation. The 159 test sources are disjoint from local training and calibration sources. This is an exploratory follow-up on a previously inspected test set.

The released MaskCLIP model was trained on the official OpenSDI training set. Of our 750 local test images, 591 came from that training set. Their inclusion gives potentially optimistic MaskCLIP performance. The main comparison therefore uses the 159 official-test-origin images. The 750-image table is supplementary and cannot establish an unseen-data advantage.

MaskCLIP is evaluated using the original image classification head, with a continuous score taken from its logits. The faster classification-only path was checked against a full forward pass. Checkpoint keys loaded strictly. Source revisions, checksum and adapter details are recorded in outputs/maskclip/metrics.json. No MaskCLIP retraining or checkpoint selection on our test scores was performed.

Training budgets differ. MaskCLIP uses the released authors-trained checkpoint; LENS classifiers use the local 3,500-image training split. This experiment compares the available systems. It does not isolate an architecture advantage under matched training data.

## Primary clean comparison

| Model | Overall AUROC | Small-edit AUROC | Small-edit recall | False alarms |
|---|---:|---:|---:|---:|
| C2 | 0.922 | 0.906 | 5/28 (17.9%) | 3/48 (6.2%) |
| LENS | 0.896 | 0.844 | 4/28 (14.3%) | 3/48 (6.2%) |
| MaskCLIP | 0.980 | 0.964 | 22/28 (78.6%) | 2/48 (4.2%) |

## Degradation comparisons on the same 159 images

| Condition | Model | AUROC | Small-edit recall | False-positive rate |
|---|---|---:|---:|---:|
| clean | C2 | 0.922 | 17.9% | 6.2% |
| clean | LENS | 0.896 | 14.3% | 6.2% |
| clean | MaskCLIP | 0.980 | 78.6% | 4.2% |
| jpeg90 | C2 | 0.633 | 17.9% | 6.2% |
| jpeg90 | LENS | 0.708 | 17.9% | 10.4% |
| jpeg90 | MaskCLIP | 0.941 | 85.7% | 27.1% |
| jpeg70 | C2 | 0.611 | 17.9% | 6.2% |
| jpeg70 | LENS | 0.694 | 32.1% | 16.7% |
| jpeg70 | MaskCLIP | 0.963 | 85.7% | 10.4% |
| jpeg50 | C2 | 0.611 | 25.0% | 6.2% |
| jpeg50 | LENS | 0.689 | 32.1% | 14.6% |
| jpeg50 | MaskCLIP | 0.889 | 50.0% | 6.2% |
| resize50 | C2 | 0.478 | 82.1% | 75.0% |
| resize50 | LENS | 0.657 | 46.4% | 50.0% |
| resize50 | MaskCLIP | 0.980 | 78.6% | 2.1% |
| resize25 | C2 | 0.534 | 96.4% | 83.3% |
| resize25 | LENS | 0.665 | 67.9% | 66.7% |
| resize25 | MaskCLIP | 0.966 | 60.7% | 2.1% |

JPEG qualities 90, 70 and 50 use PIL JPEG export with chroma subsampling 2. Resizing uses bicubic interpolation to 50% or 25% of each original dimension, saved losslessly as PNG. The same transformed pixels are supplied to each detector before its own preprocessing. No test-time augmentation or retraining was used.

## Clean-image uncertainty on the primary subset

| Model | Overall AUROC 95% interval | Small-edit recall 95% interval |
|---|---:|---:|
| C2 | 0.861–0.972 | 3.6–32.1% |
| LENS | 0.830–0.950 | 3.6–28.6% |
| MaskCLIP | 0.959–0.994 | 60.7–92.9% |

The paired 95% interval for MaskCLIP minus LENS overall AUROC is [0.027, 0.150]. Intervals condition on the fitted models and validation thresholds and use 5,000 paired stratified resamples. Test source IDs are unique. They do not include training or threshold-selection uncertainty.

![Paired robustness comparison](maskclip-robustness.png)

## Supplementary clean comparison on all 750 images

| Model | Overall AUROC | Small-edit AUROC | Small-edit recall | False alarms |
|---|---:|---:|---:|---:|
| C2 | 0.880 | 0.864 | 18/144 (12.5%) | 8/292 (2.7%) |
| LENS | 0.917 | 0.886 | 15/144 (10.4%) | 6/292 (2.1%) |
| MaskCLIP | 0.992 | 0.985 | 124/144 (86.1%) | 7/292 (2.4%) |

## Presentation boundaries

All examples are from the existing public SD1.5 dataset subset. Small edit area refers to the stored original mask ratio, not a newly verified post-resize mask. Below-1% edits, face-specific accuracy, plate-specific accuracy and pixel localization are not tested here. The primary subset is small, so report its counts and bootstrap intervals. AUROC and recall cannot be directly substituted for the pixel IoU/F1 on the OpenSDI leaderboard.

See outputs/presentation_comparison/metrics.json for paired 95% intervals and outputs/robustness/metrics.json for the full LENS robustness experiment using its original clean calibration policy. Do not combine numbers from different calibration policies into one operating-point comparison.
