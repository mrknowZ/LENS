# LENS small-edit pilot

Working protocol, 13 December 2026. This exploratory extension leaves the existing
preregistration, fixed split and 5,000-image model unchanged.

**Question** — Does adding native-resolution object evidence to the frozen
whole-image detector improve recall for AI edits below 1% of image area at a
validation false-positive target of 5%?

## Sources and eligibility

| Source | Role | Limitation |
|---|---|---|
| [CCPD](https://github.com/detectRecog/CCPD) via [30k subset](https://huggingface.co/datasets/zenitsu09/ccpd-subset-30k) | Vehicle originals and plate corners | Detection labels alone do not establish forgery or authenticity. Check repeated plates and subset provenance. |
| [BitMind face-swap](https://huggingface.co/datasets/bitmind/face-swap) | Inspect public training shard for facial edits | Require corresponding originals and edit masks before including pairs in the primary endpoint. |
| [FaceForensics++](https://github.com/ondyari/FaceForensics) | Matched video frames and method-specific masks | Request official access. Check mask type and frame alignment. Use one frame per source for the pilot. |
| [OSTF](https://github.com/qcf-568/OSTF) | Transfer test on edited scene text | General text performance cannot establish plate accuracy. |

Keep images and identifiers in ignored data/pilot. Record source versions,
terms and attribution before use. Do not publish raw images or personal identifiers.

## First run and reproduction

From lens-forensics with the project environment, run
`python -m scripts.prepare_small_edit_pilot` (requests, pyarrow, numpy and OpenCV).
The script verifies SHA-256 hashes, reads the first 24,000,000 bytes of the
CCPD mirror and the BitMind training parquet, and uses [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
at score 0.80. The two dataset cards list MIT and Apache-2.0 respectively.
Check upstream rights separately before redistribution.

The first 250 eligible distinct plate codes and 250 swap-named face rows
gave 500 distinct decoded pixel hashes. Two runs produced identical
`data/pilot/inventory.json` files. Indices refer to zero-based ZIP entries
and parquet rows respectively. This convenience sample is for pipeline checks only.
The median plate polygon covered 2.20% of the frame, with 26 below 1%.
YuNet returned at least one box in 247 of 250 face images. This measures
box availability, not correctness or deepfake detection.

**Next milestone** — Obtain matched full-frame originals, edits and masks.
The face parquet contains filename, image and index only. CCPD contains plate
annotations without edited counterparts. No pairs have been admitted to training.

## Completed follow-up

The existing labeled 5,000-image dataset supported score-fusion retraining and
evaluation at a 5% validation false-positive target. All 500 candidates were
scored with GPU encoders, including context-crop diagnostics. See the
[findings and comparison figure](small-edit-pilot-findings.md).
The retrained classifier lost small-edit recall. The existing fusion remains
the demonstration model. The remaining pairing milestone still applies to
training and evaluating a detector specifically for plates and localized faces.

## Execution order

1. Collect 250 independent vehicle sources and 250 face sources. Check
   duplicate hashes, near duplicates and shared identities including donors.
   Split connected groups by source, vehicle, video and identity before making edits.
   Aim for 60/20/20 train/validation/test per domain, seed 42. Freeze the manifest.
2. Match one genuine image with one verified AI edit per source. Save the
   editing method, binary changed-region mask and alignment checks. For plates,
   review whether digits actually changed. Keep conventional composites as separate
   controls. Apply the same export settings to both classes. Hold out an editor.
3. Measure mask pixels divided by full-frame pixels before resizing. Report
   (0, 0.5%), [0.5%, 1%), [1%, 5%] and above 5%. Exclude unknown areas from
   size claims. A plate or face rectangle measures object size only.
4. Compare frozen C2, frozen C2 + CLIP + DINOv2, automatic context crops,
   overlapping tiles and combined scores on identical images. Compute local C2
   before resizing. Fit fusion on training groups only. At inference use one image,
   no masks or annotations. Fall back to global scores on detector misses and
   report miss rates. Use annotated crops only as a separate diagnostic.
5. Choose each threshold on validation originals allowing at most 5% false
   positives. Lock before testing. Report test recall below 1% and actual false
   alarms by domain with counts, AUROC, precision, F1 and paired source-bootstrap
   intervals. Report pixel IoU only for verified masks. Repeat under matched JPEG
   compression and resizing and on unseen editors.
6. With 50 test originals per domain each false alarm moves the rate by two
   percentage points. Treat this as feasibility evidence. Expand toward 10,000
   total images only after reviewing uncertainty, failures and coverage.
