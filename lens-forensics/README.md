# LENS: Localized Evidence for Small-Area AI Edits

**Working Paper:** *Evidence Dilution in AI-Edited Photographs: Training-Free Local Forensic Cues for Detecting and Localizing Small-Area Generative Edits*  
**Authors:** Ali Sher Haidari (23-CP-83) & Aqib Ali (23-CP-47) — 7th Semester Computer Engineering, UET Taxila  
**Course:** CP-40X Image Processing & Analysis Lab — Complex Engineering Problem (WP1, WP2, WP3 | CLO-2 | PLO-3)

---

## Scientific Thesis
State-of-the-art AI-generated image detectors achieve >95% accuracy on fully synthetic images but collapse near random chance when a photograph is manipulated over `<= 5%` of its area. **LENS** tests the falsifiable **Evidence Dilution Hypothesis**: holding patch-level forensic cues fixed, replacing global average pooling with order-statistic (`Top-k`) pooling recovers detection sensitivity in the `0–5%` edit regime without resizing inputs to `224x224`.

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
