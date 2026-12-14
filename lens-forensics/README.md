# 🔬 LENS: Localized Evidence for Small-Area AI Edits

The step-by-step LENS and MaskCLIP comparison runs with `start-demo.cmd` at
`http://127.0.0.1:8520`. See the [research status and evaluation guide](docs/research/project-status-and-evaluation.md)
for baselines, related papers, camera-photo interpretation and current limitations.

## Present the demo

Double-click `start-demo.cmd` and open http://127.0.0.1:8520.
Upload an image, drop it onto the input area, or copy image pixels and press Ctrl+V.
Click **Compare both models** to run LENS fusion and the official MaskCLIP model
on the same upload. The first request loads both models. The page compares model
inputs, actual extracted features, diagnostic maps, scores and decisions. It uses
separate thresholds from the same 161-image clean calibration set, matching the
primary presentation comparison. LENS uses 0.623007 and MaskCLIP uses 0.727369.
Scores have different scales and are screening evidence. Both maps have
unvalidated localization accuracy. CUDA and the existing local MaskCLIP checkpoint
are required. No new downloads are made during upload. Half-precision LENS GPU
results can vary slightly with batch size.

## Diagrams and research draft

![Methodology flowchart](docs/diagrams/methodology.png)

- [Flowchart as a vector PDF](docs/diagrams/methodology.pdf)
- [Editable vector flowchart](docs/diagrams/methodology.svg)
- [Interactive code graph](graphify-out/graph.html)
- [Code graph report](graphify-out/GRAPH_REPORT.md)
- [Research paper PDF](docs/research/LENS-research-paper.pdf)
- [Editable research paper](docs/research/LENS-research-paper.docx)
- [Fusion results](docs/research/metrics.json)

Regenerate the flowchart with `python -m scripts.draw_methodology`.
The Graphify 0.9.129 AST graph covers supported source files, excluding data,
model weights, caches, notebooks and generated outputs. It contains inferred
relationships as well as parsed relationships. Use each edge's provenance
when interpreting it. To regenerate, install `graphifyy==0.9.129`, run
`graphify extract . --code-only`, then set `GRAPHIFY_BACKEND=none` and run
`graphify cluster-only .`. Community names are numerical.

**Working Paper:** *Detecting Small AI Edits with Native-Resolution Frequency Features and CLIP*
**Authors:** Ali Sher Haidari (23-CP-83) & Aqib Ali (23-CP-47) — 7th Semester Computer Engineering, UET Taxila
**Course:** CP-40X Image Processing & Analysis Lab — Complex Engineering Problem (WP1, WP2, WP3 | CLO-2 | PLO-3)

---

## GPU feature fusion

Use the expanded manifest and the fitted C2 predictions below. Both frozen encoders
run on CUDA and retain the full frame inside a padded 224 × 224 input. The image-level
probes and validation grid run on CPU. The original 800-image CLIP cache uses a
different preprocessing pipeline and stays separate.

```powershell
.venv\Scripts\python.exe -m scripts.extract_gpu5000 dino --path-prefix "G:\My Drive"
.venv\Scripts\python.exe -m scripts.extract_gpu5000 clip --path-prefix "G:\My Drive"
.venv\Scripts\python.exe -m scripts.train_gpu_fusion
```

The extractor resumes in 250-image blocks under `data/features/gpu5000`. Use a fresh
cache if pixels or preprocessing change. The fitted probes, validation-selected
weights, thresholds and results are in `outputs/gpu5000`. The live frequency
screen continues to use the C2 baseline.

## Expanded OpenSDID experiment

The C2 LightGBM detector trained on 3,500 images reached 0.885 training AUROC,
0.851 validation AUROC (750 images) and 0.880 test AUROC (750 images, 95% CI
0.853–0.907). The small-edit test compared 144 edits covering 1–5% of the image
with 292 authentic images. AUROC was 0.864 (95% CI 0.831–0.896).

| Matched test group | Earlier C2 AUROC | Retrained C2 AUROC | Paired change (95% CI) |
|---|---:|---:|---:|
| Original 159 | 0.927 | 0.922 | −0.005 (−0.022 to +0.010) |
| Original 28 small edits and 48 authentic | 0.917 | 0.906 | −0.011 (−0.036 to +0.009) |
| New 591 | 0.826 | 0.869 | +0.043 (+0.030 to +0.058) |
| New 116 small edits and 244 authentic | 0.805 | 0.852 | +0.047 (+0.030 to +0.066) |

The improvement was confined to the newly sampled holdout. Intervals use 5,000
paired stratified bootstrap draws and describe test sampling uncertainty for fixed
models. Both models used seed 42 and a 24,576-patch budget.

At the validation-selected cutoff of 0.49065, C2 correctly flagged 442 of 458
positive images, including 140 of 144 small edits. It also flagged 100 of 292
authentic images (34.25% false-positive rate). Accuracy was 84.53% and F1 was
0.884. A flag alone is weak evidence of manipulation at this operating point.

On the official SD1.5 benchmark, Wang et al. reported accuracy and F1 of 77.70%
and 0.7588 for FreqNet, 79.28% and 0.7941 for NPR, and 92.72% and 0.9264 for
MaskCLIP. Differences in sampling, training and decision thresholds prevent a
direct ranking. [OpenSDI, CVPR 2025, Table 4](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_OpenSDI_Spotting_Diffusion-Generated_Images_in_the_Open_World_CVPR_2025_paper.pdf#page=7)

The local split includes 2,000 authentic images, 2,500 partial edits and 500 fully
generated images. It retains the original 800 records and adds 4,200 SD1.5 images
from [OpenSDI_train](https://huggingface.co/datasets/nebula/OpenSDI_train)
(Wang et al., CC BY-SA 4.0, converted to PNG). The original subset came from
[OpenSDI_test](https://huggingface.co/datasets/nebula/OpenSDI_test), including its
local training records. This is a custom split. Do not report it as the official benchmark.

The expansion script pins the dataset revision, excludes repeated numeric source IDs
and duplicate decoded images, and uses mask areas to oversample small edits.
It keeps the original 159 test images separate from 591 new test images for paired
comparisons. The new test set is a local holdout from the public training collection.
All generators represented in this run are SD1.5. No edited image covers less than 1%.

Run from the project folder with the original Google Drive mirror mounted. Skip the
download step when the expanded manifest and images are present.

```powershell
.venv\Scripts\python.exe -m scripts.expand_opensdi --path-prefix "G:\My Drive"
.venv\Scripts\python.exe -m scripts.train_fixed_split --manifest data/expanded/manifest.json --path-prefix "G:\My Drive" --c2-only --workers 5 --output-dir outputs/expanded
.venv\Scripts\python.exe -m scripts.evaluate_fixed_split --output-dir outputs/expanded --baseline-dir outputs/fixed_split
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The frequency detector uses the expanded C2 model, with the cutoff selected on validation.
The localization workbench uses its own earlier models. The original CLIP cache covers
only 800 images. Keep the frozen C2 baseline in `outputs/fixed_split` for comparisons.

## Original 800-image experiment

The exploratory image-level experiment uses 800 OpenSDID images from 798 distinct source IDs.
The manifest assigns 480 images to training, 161 to validation and 159 to testing.
An earlier 512-pixel center crop removed some edits entirely. This run retains the full
image for C2, pads to multiples of eight and uses masks only for patch supervision.
LightGBM uses up to 24,576 patches and seed 42. A logistic regression uses cached CLIP embeddings.
Validation AUROC for edits up to 5% selected 75% C2 and 25% CLIP from five weights spaced 0.25 apart.
Each classification threshold maximizes sensitivity minus false-positive rate on all validation images.

| Detector | Train AUROC | Validation AUROC | Test AUROC | Test AUROC for 1–5% edits | Test accuracy | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| CLIP probe | 1.000 | 0.808 | 0.734 | 0.708 | 62.89% | 0.694 |
| Frequency only (C2) | 0.885 | 0.861 | 0.927 | 0.917 | 84.28% | 0.882 |
| Validation-selected blend | 1.000 | 0.887 | 0.876 | 0.839 | 81.76% | 0.861 |

The small-edit comparison uses 28 positives and 48 authentic images. The blend gained
0.131 AUROC over CLIP (paired stratified bootstrap 95% interval 0.058–0.202, 5,000 draws).
The full test includes 27 fully generated images. With those removed, the blend achieved
0.857 AUROC. No positive covered less than 1%. The previous experiments used this dataset,
so independently verify the exploratory C2 result on new sources before claiming generalization.
The earlier three-seed scores aggregate overlapping test sets and use different preprocessing.

Wang et al. reported 92.72% accuracy and 0.9264 F1 for MaskCLIP on the official SD1.5
test set. Our smaller local split and threshold protocol preclude a direct ranking.
[OpenSDI, CVPR 2025, Table 4](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_OpenSDI_Spotting_Diffusion-Generated_Images_in_the_Open_World_CVPR_2025_paper.pdf#page=7)

Run from this folder with the manifest and CLIP cache in `data/features` and the raw
OpenSDID mirror mounted under the supplied path.

```powershell
.venv\Scripts\python.exe -m scripts.train_fixed_split --path-prefix "G:\My Drive"
.venv\Scripts\python.exe -m scripts.evaluate_fixed_split
.venv\Scripts\python.exe -m pytest -q
```

The trained models, scores, metrics and thresholds live in `outputs/fixed_split/`.
Diagnostics write to `outputs/diagnostics/`. Earlier reports, logs and named runs live in
`archive/`. The original six-stage application and localization experiments follow below.

## Original research question

Does top-k pooling improve small-edit sensitivity over mean pooling with identical patch scores?
The archived runs showed no consistent advantage.

## Six-Stage Pipeline
0. **Stage 0 (`lens/stage0_covariates.py`)**: EXIF/C2PA inspection, JPEG Quality Factor estimation, normalized Laplacian blur variance, Haar HH wavelet MAD noise floor, and Cb/Cr chroma blockiness.
1. **Stage 1 (`lens/stage1_c*.py`)**: Non-overlapping `p x p` patch extraction at native or `512x512` resolution:
   - `C1`: 2x2 Neighboring Pixel Relationships (NPR) moments & directional energy ratios (`Eh/Ev`)
   - `C2`: 8x8 2D DCT radial band ratios, checkerboard parity index, and QF-normalized Haar DWT energies
   - `C3`: 3x3 SRM high-pass residual variance, kurtosis, lag-1 autocorrelation, and spectral flatness
   - `C4` *(Colab GPU / `.npz` cache)*: Frozen SD1.5 / SD2.1 VAE patch LPIPS reconstruction error
   - `C5` *(Colab GPU / `.npz` cache)*: Frozen DINOv2 patch Mahalanobis distance
2. **Stage 2 (`lens/stage2_patch_scorer.py`)**: Boundary-ring-excluded (`dilate(M, r) XOR erode(M, r)`) patch scorer supporting LightGBM, L2 Logistic Regression, and 3-layer MLP.
3. **Stage 3 (`lens/stage3_pooling.py`)**: Anti-dilution pooling (`MeanPooling`, `MaxPooling`, `TopKPooling`, `TextureWeightedTopKPooling`).
4. **Stage 4 (`lens/stage4_localization.py`)**: Bilinear upsampling, RGB-guided bilateral/guided contour snapping, thresholding at validation `tau`, and small connected-component pruning.
5. **Stage 5 (`lens/stage5_calibration.py`)**: Temperature scaling, quality-conditioned Mondrian split-conformal abstention, and Gini / top-1% energy 4-class forensic triage (`Unaltered`, `Fully AI-Generated`, `AI-Edited`, `Traditionally Edited`).

## Repository Structure
```text
lens-forensics/
├── .agent/rules/forensics_standards.md
├── configs/default.yaml
├── lens/
│   ├── __init__.py
│   ├── stage0_covariates.py
│   ├── stage1_c1_npr.py
│   ├── stage1_c2_frequency.py
│   ├── stage1_c3_noise.py
│   ├── stage1_c4_vae.py
│   ├── stage1_c5_dino.py
│   ├── stage2_patch_scorer.py
│   ├── stage3_pooling.py
│   ├── stage4_localization.py
│   ├── stage5_calibration.py
│   └── metrics.py
├── data_pipeline/
│   ├── datasets.py
│   ├── generate_controlled_edits.py
│   └── degradations.py
├── baselines/
│   ├── run_aeroblade.py
│   ├── run_npr.py
│   └── run_trufor.py
├── scripts/
│   ├── extract_cpu_features.py
│   ├── train_and_ablate.py
│   └── generate_paper_artifacts.py
├── app/
│   ├── api.py
│   └── streamlit_app.py
├── notebooks/
│   ├── colab_gpu_extract.ipynb
│   └── rtx4070_gpu_training.ipynb
├── tests/
│   └── test_pipeline.py
├── PREREGISTRATION.md
├── AI_ENGINEERING_LOG.md
├── requirements.txt
└── README.md
```

## Quick Start (CPU & Local RTX 4070 GPU / Jupyter)
```bash
# 1. Install PyTorch CUDA (for local NVIDIA GPU, e.g. RTX 4070 Laptop 8 GB)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2. Install core + GPU/Jupyter packages (keep CUDA torch intact)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

pytest -v
python -m scripts.extract_cpu_features --help
python -m scripts.train_and_ablate --run-local-benchmark --device cuda --model-type mlp
python -m scripts.generate_paper_artifacts
jupyter lab notebooks/rtx4070_gpu_training.ipynb
uvicorn app.api:app --reload
streamlit run app/streamlit_app.py
```
