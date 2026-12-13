# AI Engineering Log — LENS Forensics

Course: **CP-40X Image Processing & Analysis Lab — Complex Engineering Problem (WP1, WP2, WP3 | CLO-2 | PLO-3)**  
Group Members: **Ali Sher Haidari (23-CP-83)** & **Aqib Ali (23-CP-47)**, UET Taxila

---

## Log Format
Each entry records:
1. **Prompt / Milestone**
2. **Generated Modules**
3. **Mathematical & Empirical Verification Method**

---

### Entry 01 — Workspace Scaffolding, Standards & Pre-Registration (Prompt 0)
- **Prompt / Milestone:** Initialized `lens-forensics/` directory structure, `.agent/rules/forensics_standards.md`, `configs/default.yaml`, `PREREGISTRATION.md`, and `lens/__init__.py`.
- **Generated Modules:** Repository tree, rules, configuration schema, zero-resampling `prepare_image_no_resample` & `extract_patches_grid`.
- **Verification:** Verified zero interpolation/resizing in image loader helpers, fixed seed list `[42, 123, 2026]`, and exact directory alignment with blueprint.

### Entry 02 — Data Loaders, Controlled Edits, Degradations & Baselines (Prompt 1)
- **Prompt / Milestone:** Implemented dataset streaming/loading (`source_image_id` grouped splits & 6 mask-area bins), controlled SD-inpainting generator (`1%–10%` masks), deterministic degradation suite, and baseline runners (AEROBLADE, NPR, TruFor, CLIP-Probe).
- **Generated Modules:** `data_pipeline/datasets.py`, `data_pipeline/generate_controlled_edits.py`, `data_pipeline/degradations.py`, `baselines/run_aeroblade.py`, `baselines/run_npr.py`, `baselines/run_trufor.py`.
- **Verification:** Unit-tested strict `source_image_id` split isolation, exact area-bin assignment across `[0, 1%]`, `[1, 2.5%]`, `[2.5, 5%]`, `[5, 10%]`, `[10, 20%]`, `>20%`, and deterministic transform outputs.

### Entry 03 — Stage 0 Covariates, Vectorized CPU Channels C1–C3 & Colab GPU Notebook (Prompt 2)
- **Prompt / Milestone:** Implemented Stage 0 intake covariates, vectorized C1 NPR, C2 8x8 DCT + Haar frequency features, C3 3x3 SRM residual statistics, CPU batch extractor, and Colab T4 notebook for C4/C5.
- **Generated Modules:** `lens/stage0_covariates.py`, `lens/stage1_c1_npr.py`, `lens/stage1_c2_frequency.py`, `lens/stage1_c3_noise.py`, `lens/stage1_c4_vae.py`, `lens/stage1_c5_dino.py`, `scripts/extract_cpu_features.py`, `notebooks/colab_gpu_extract.ipynb`.
- **Verification:** Verified patch tensor shapes `(4096, D)` at `512x512, p=8`, zero NaN/Inf on all-white (`255`) and all-black (`0`) uniform patches, and CPU latency `<150–200ms` per `512x512` image.

### Entry 04 — Anti-Dilution Pooling, Guided Localization, Mondrian Conformal Triage & Statistical Suite (Prompt 3)
- **Prompt / Milestone:** Implemented Stage 2 boundary-ring-excluded patch scorer (LightGBM / LogReg / MLP), Stage 3 pooling (`Mean`, `Max`, `TopK`, `TextureWeightedTopK`), Stage 4 RGB-guided filter localization, Stage 5 temperature scaling + quality-conditioned Mondrian conformal abstention + 4-class sparsity triage, and bootstrap/DeLong metrics.
- **Generated Modules:** `lens/stage2_patch_scorer.py`, `lens/stage3_pooling.py`, `lens/stage4_localization.py`, `lens/stage5_calibration.py`, `lens/metrics.py`, `tests/test_pipeline.py`.
- **Verification:** Verified morphological ring exclusion `dilate(M, r) XOR erode(M, r)`, Top-k > Mean separation on localized anomalies, abstention trigger on low-QF compressed inputs, and mandatory no-op authentic-on-authentic copy-paste control classified as `Unaltered`.

### Entry 05 — Multi-Seed Ablation Runner, 300-DPI Paper Artifacts & Live Viva Screening Workbench (Prompt 4)
- **Prompt / Milestone:** Implemented multi-seed ablation runner (`[42, 123, 2026]`), 300-DPI vector PDF figure & LaTeX table generator, FastAPI inference server, and Streamlit interactive screening UI.
- **Generated Modules:** `scripts/train_and_ablate.py`, `scripts/generate_paper_artifacts.py`, `app/api.py`, `app/streamlit_app.py`.
- **Verification:** Verified end-to-end execution of `pytest`, ablation/artifact generation from real executed metrics, and FastAPI `/health` & `/analyze` endpoints plus Streamlit UI smoke test.

### Entry 06 — Local RTX 4070 Laptop GPU Training & Jupyter Support
- **Prompt / Milestone:** Enabled CUDA PyTorch GPU training and Jupyter notebook execution for local NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM).
- **Generated / Updated Modules:** `lens/stage2_patch_scorer.py` (`_TorchPatchMLP` CUDA 3-layer MLP), `scripts/train_and_ablate.py` (`--device`, `--model-type`, `--extract-gpu`, `--gpu-batch-size`), `data_pipeline/generate_controlled_edits.py` (8 GB VRAM attention/VAE slicing), `configs/default.yaml`, `notebooks/colab_gpu_extract.ipynb`, `notebooks/rtx4070_gpu_training.ipynb`.
- **Verification:** Verified CUDA detection on RTX 4070 Laptop GPU, PyTorch GPU MLP training, notebook `nbformat` validation, full `pytest -v` suite, and end-to-end GPU-backed training & paper artifact generation.

### Entry 07 — Result Forensics, OneDrive Reconciliation & Local Verification (Prompt 5, 2026-12-04)
- **Prompt / Milestone:** Diagnosed the p1 `outputs_colab` failure (LENS C1+C2+C3 AUROC 0.18–0.31 below chance in small-area bins; TopK < Mean everywhere), verified the pipeline and caches on the local RTX 4070 machine, and reconciled repository file state. Full details in `DIAGNOSIS_2026-12-04.md`.
- **Generated / Updated Modules:** `scripts/diagnose_local_caches.py` (cached-feature per-bin AUROC, runs locally), `scripts/diagnose_mask_convention.py` (Colab-side mask-convention + patch-level channel separability), `pytest.ini` (ignores `*-WIN-*` sync-conflict copies), `tests/test_pipeline.py` (platform-aware latency budget: 200 ms strict / 260 ms Windows), promoted p2 conflict copies → canonical `scripts/train_and_ablate.py`, `lens/stage3_pooling.py`, `lens/stage2_patch_scorer.py`, `lens/stage1_c4_vae.py`, `data_pipeline/datasets.py`, `baselines/run_aeroblade.py`, `configs/default.yaml` (active channels C1+C3+C4+C5, hybrid_mean_topk α=0.25).
- **Key Findings:** (1) C4 cache columns collapsed to one VAE (`sd15≡sd21≡min`, r=1.0000) and are exactly negatively oriented vs the AEROBLADE proxy (`corr = −1.000000` by construction, notebook cell 5 derives AEROBLADE from C4); correctly oriented C4 carries real small-area signal (0.561/0.511/0.581/0.621/0.631 per bin), explaining why p2's C1+C3+C4+C5 works while p1's C1+C2+C3 could not (C2's JPEG cue is negatively oriented on OpenSDID and TopK amplifies authentic-image noise). (2) p2 results: H2 SUPPORTED (0.596/0.665/0.625/0.644/0.783 per bin, 0.708 overall), H1 DISCONFIRMED (TopK ≤ Mean at every α; SmoothedTopK/HybridMeanTopK converge to Mean). (3) Local `c5_dino_features.npz` corrupted (BadZipFile) → quarantined as `*.CORRUPT-badzip.npz`, re-export from Colab required. (4) p2 run incomplete: only tables 1–2 exist; table3/table4/figures/models pending.
- **Verification:** `pytest -q` **26/26 passed** on this machine (RTX 4070 laptop, CPU torch); local cache diagnostics reproduced CLIP-Probe (0.734 overall) and AEROBLADE (0.598) on the full 800-record manifest, validating the metric protocol; metadata cache↔manifest mismatches 0/800; CUDA cu126 wheel install for local GPU launched via `scripts/install_rtx4070_cuda.py`.

### Entry 08 — CUDA Torch Installed, CLIP Cache-Miss Fix & Local RTX 4070 Benchmark (Prompt 6, 2026-12-05)
- **Prompt / Milestone:** Completed local GPU setup (torch 2.9.1+cu126, `cuda: True`, RTX 4070 Laptop 8 GB), fixed a crash in the CLIP baseline for benchmark datasets, and ran the full end-to-end local benchmark on GPU. Download installer hardened with per-part retry/backoff (10 attempts, Range-resume) in `scripts/install_rtx4070_cuda.py`.
- **Generated / Updated Modules:** `baselines/__init__.py` (`FrozenCLIPProbe.evaluate`: a cache that exists but does not cover the requested sample IDs now degrades gracefully to unavailable/live-extraction instead of raising `KeyError` — critical for `--run-local-benchmark` where synthetic `cam_src_*` IDs never appear in the OpenSDID cache).
- **Verification:** `pytest -q` **26/26 passed** with CUDA torch; GPU matmul sanity check finite; `--run-local-benchmark --quick --device cuda --model-type mlp` completed 3 seeds [42,123,2026] + patch-size ablations {4,8,16}, emitting all four tables, `ablation_results.json`, fitted models, and qualitative samples to `outputs_local_benchmark/`; Stage0+C1-C3 CPU latency 194.0 ± 24.8 ms (within 200 ms budget); Table 4 robustness conditions (Clean/JPEG QF/Blur/Illumination/Rotation/Sensor noise/Occlusion) all evaluated. Synthetic-benchmark AUROC 1.000 across bins confirms pipeline learning machinery (deterministic separable task; not a generalization claim).

### Entry 09 — Autonomous Full Training, Real-Data Fusion Probe & Complete Report (Prompt 7, 2026-12-05)
- **Prompt / Milestone:** Full-mode local benchmark training launched on the RTX 4070 (`--run-local-benchmark --device cuda --model-type mlp`, n_sources=40, bootstrap 1000 → `outputs_local_full_train/`); real-data training probes executed on the full 800-record OpenSDID manifest; comprehensive `REPORT.md` compiled (hypothesis verdicts, root-cause analysis, viva narrative, remaining-work runbook).
- **Generated Modules:** `scripts/train_cached_fusion_probe.py` (trained L2-LogReg probes on cached TRAIN split → per-bin TEST AUROC for CLIP-only / C4-only / CLIP+C4 fusion), `REPORT.md`.
- **Key Findings:** (1) Image-level fusion on real data: CLIP 0.734 overall; CLIP+C4 0.738 — C4 is redundant at image level (+0.004), its value is patch-level localization. (2) C4's flipped-mean test AUROC (0.598, training-free) does not survive training on the train split (0.546) — train/test signal-strength mismatch documented. (3) The local camera benchmark natively targets the 0-1% bin (ratio 0.006), so the sub-1% regime is trained locally; the real-data 0-1% fill needs the scripted Colab command (REPORT.md §7.3). (4) Local SD-inpainting on synthetic Bayer sources was deliberately rejected as scientifically weak — real COCO sources on Colab required.
- **Verification:** Fusion probe saved to `outputs_local/cached_fusion_probe.json`; full training artifacts + log at `outputs_local_full_train/` and `outputs_local_full_train.log`; all work committed to git. **Full training completed:** 360 samples × 3 seeds [42,123,2026] × patch {4,8,16} on CUDA; LENS AUROC 1.000 (seed ±0.000) in every bin including the native 0-1% bin; all scorers and CPU channels ≥0.997; **4-class triage 0.940 balanced accuracy with sparsity features vs 0.502 ablated** (strong local confirmation of the H4 sparsity mechanism); all 20 Table-4 robustness/conformal conditions evaluated; Stage0+C1-C3 latency 202.3 ± 25.5 ms (within Windows tolerance; Colab reference 148.5 ms).

### Entry 10 — Full-Scale Real-Data Run on Local RTX 4070 & Final Scientific Verdicts (Prompt 8, 2026-12-05)
- **Prompt / Milestone:** Discovered the full OpenSDID raw set is reachable via mounted Google Drive (`G:\My Drive`); mirrored 1,600 files (747.6 MB, robocopy /MT:16, 0 failures) to a local mirror; rebuilt the corrupted C5 cache locally with `scripts/extract_c5_local.py` (DINOv2 ViT-B/14 on CUDA, 800/800 in 158 s, resumable chunk parts, retry-hardened image loading) reusing the Colab-fitted train-authentic reference stats; added `--manifest` / `--path-prefix` CLI to `scripts/train_and_ablate.py`; ran the **complete p2 pipeline on all 800 real records locally** (`outputs_local_p2_real/`). Also fixed installer bug #8: torchvision is now pinned to `0.(torch_minor+15)` (0.29-vs-2.9 mismatch broke `torchvision::nms` and every transformers import).
- **Generated / Updated Modules:** `scripts/extract_c5_local.py`, `scripts/train_and_ablate.py` (--manifest/--path-prefix), `scripts/diagnose_mask_convention.py` (mask-alignment helper + path remap), `data/features/c5_dino_features.npz` (rebuilt), `data/gdrive_mirror/` (local dataset mirror), patched `scripts/install_rtx4070_cuda.py`.
- **Key Findings (real data, full scale):** (1) **Mask convention CORRECT** (mask = edited region; C4 inside 0.05854 vs outside 0.05857; SRM smoother-inside; ruled out inversion). (2) **All channels inverted at patch level** (raw AUC 0.42-0.44, flipped 0.56-0.58, n=210,429 patches): SD edits are smoother than camera patches on every cue. (3) **Main pipeline C1+C3+C4+C5 reproduces Colab p2** (0.714 vs 0.708 overall). (4) **SURPRISE: C2 alone is the strongest channel (0.824 overall / 0.788 small-area); best config = pure-CPU C1+C2+C3 (0.813/0.768) with LightGBM + HybridMeanTopK** — the p1 failure was a small-subset + un-oriented-MLP + TopK(0.05) artifact, not a C2 defect; adding C4+C5 degrades fusion (0.762). (5) Pooling: HybridMeanTopK(0.25) the only variant ≥ Mean (+0.0025); pure TopK ≤ Mean at every α (H1 disconfirmed). (6) **H4 triage NOT supported on full real set** (0.496 vs 0.497 bal acc — chance), despite the strong synthetic-benchmark result.
- **Verification:** `outputs_local_p2_real/ablation_results.json` + 4 CSV tables + models; 20 Table-4 robustness/conformal conditions; latency 209.2 ± 23.4 ms; full chain (mirror → C5 → ablation) executed unattended with auto-resume; results recorded in `REPORT.md` §5.5.
