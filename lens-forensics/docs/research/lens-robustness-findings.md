# LENS robustness on OpenSDID

JPEG compression and downsampling reduced discrimination for both frozen methods. LENS fusion ranked images better than C2 under every tested transformation, while its clean operating threshold produced more false positives in every degraded condition.

![Overall AUROC and false-positive rate by transformation](lens-robustness.png)

## Protocol

The same 750 images were scored in all six conditions, with 458 manipulated images and 292 authentic images. The small-edit analysis pairs the 144 images with 1–5% edited area with all 292 authentic images. JPEG was re-encoded at qualities 90, 70 and 50 with 4:2:0 chroma subsampling. Resize conditions scale each dimension to 50% or 25% using bicubic interpolation, then save as PNG without upscaling.

Thresholds were 0.592078 for C2 and 0.598759 for LENS fusion (0.70 C2 + 0.20 CLIP + 0.10 DINOv2). Each cutoff maximized recall with a 5% false-positive budget on 750 clean local calibration images. Both cutoffs yielded 15/306 calibration false positives and were held fixed across conditions. The cross-model comparison calibrates on 161 official-test-origin images, so its fixed-threshold rates can differ.

## Results

| Condition | Method | Overall AUROC | Small-edit AUROC | Small-edit recall | False-positive rate |
|---|---|---:|---:|---:|---:|
| Clean | C2 | 0.880 | 0.864 | 21.5% (31/144) | 5.1% (15/292) |
| Clean | LENS fusion | 0.917 | 0.886 | 31.9% (46/144) | 4.1% (12/292) |
| JPEG 90 | C2 | 0.560 | 0.554 | 18.8% (27/144) | 13.0% (38/292) |
| JPEG 90 | LENS fusion | 0.760 | 0.686 | 34.7% (50/144) | 12.0% (35/292) |
| JPEG 70 | C2 | 0.552 | 0.540 | 21.5% (31/144) | 17.1% (50/292) |
| JPEG 70 | LENS fusion | 0.720 | 0.640 | 49.3% (71/144) | 25.3% (74/292) |
| JPEG 50 | C2 | 0.582 | 0.579 | 22.2% (32/144) | 15.8% (46/292) |
| JPEG 50 | LENS fusion | 0.729 | 0.664 | 52.8% (76/144) | 26.7% (78/292) |
| Resize 50% | C2 | 0.395 | 0.374 | 87.5% (126/144) | 91.1% (266/292) |
| Resize 50% | LENS fusion | 0.725 | 0.636 | 77.1% (111/144) | 52.4% (153/292) |
| Resize 25% | C2 | 0.477 | 0.469 | 98.6% (142/144) | 96.2% (281/292) |
| Resize 25% | LENS fusion | 0.739 | 0.660 | 86.8% (125/144) | 72.6% (212/292) |

LENS fusion's overall AUROC fell from 0.917 clean to 0.720–0.760 after transformation. Its small-edit AUROC fell from 0.886 to 0.636–0.686. With resizing, its small-edit recall rose from 31.9% to 77.1% and 86.8%, while the false-positive rate increased from 4.1% to 52.4% and 72.6%. C2 flagged 91.1% and 96.2% of authentic images at those resize levels. The paired recall and false-positive rates show how often the unchanged thresholds flagged both authentic and manipulated images after resizing.

The table gives exploratory point estimates on the previously inspected local test split. Clean scores come from the frozen cache. Three image reruns matched C2 exactly and differed by at most 0.00048 across the encoder scores.

[Metrics](../../outputs/robustness/metrics.json) · [Score archive](../../outputs/robustness/scores.npz) · [PDF figure](lens-robustness.pdf)
