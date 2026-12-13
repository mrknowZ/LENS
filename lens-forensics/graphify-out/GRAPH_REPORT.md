# Graph Report - lens-forensics  (2026-12-13)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 908 nodes · 2742 edges · 30 communities (28 shown, 2 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 95 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `fb2e1652`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- numpy
- app/__init__.py
- train_fixed_split.py
- stage1_c5_dino.py
- cv2
- argparse
- default.yaml
- stage1_c4_vae.py
- stage3_pooling.py
- baselines/__init__.py
- prepare_image_no_resample
- Stage5Calibrator
- load_rgb_image
- extract_stage0_covariates
- load_config
- datasets.py
- test_pipeline.py
- generate_controlled_edits.py
- .evaluate
- .evaluate
- ndarray
- run_trufor
- SampleRecord
- extract_features_batch
- _make_camera_like_image
- build_local_camera_benchmark
- json
- _compute_dct_descriptors
- run_trufor.py

## God Nodes (most connected - your core abstractions)
1. `run_experiments()` - 62 edges
2. `SampleRecord` - 52 edges
3. `prepare_image_no_resample()` - 37 edges
4. `load_rgb_image()` - 36 edges
5. `extract_stage0_covariates()` - 34 edges
6. `build_local_camera_benchmark()` - 30 edges
7. `extract_c2_frequency()` - 29 edges
8. `PatchScorer` - 28 edges
9. `run_forensic_analysis()` - 28 edges
10. `Stage5Calibrator` - 27 edges

## Surprising Connections (you probably didn't know these)
- `load_or_bootstrap_artifacts()` --uses--> `Stage5Calibrator`  [INFERRED]
  app/__init__.py → lens/stage5_calibration.py
- `run_forensic_analysis()` --uses--> `Stage5Calibrator`  [INFERRED]
  app/__init__.py → lens/stage5_calibration.py
- `_extract_cpu_channels()` --uses--> `Stage0Covariates`  [INFERRED]
  app/__init__.py → lens/stage0_covariates.py
- `test_nan_inf_safety_on_uniform_images()` --uses--> `Stage0Covariates`  [INFERRED]
  tests/test_pipeline.py → lens/stage0_covariates.py
- `NPRBaseline` --uses--> `SampleRecord`  [INFERRED]
  baselines/run_npr.py → data_pipeline/datasets.py

## Import Cycles
- None detected.

## Communities (30 total, 2 thin omitted)

### Community 0 - "numpy"
Cohesion: 0.06
Nodes (45): bootstrap_ci(), compute_ap(), compute_aurc(), compute_auroc(), compute_balanced_accuracy(), compute_boundary_tolerant_f1(), compute_brier_score(), compute_confusion_matrix() (+37 more)

### Community 1 - "app/__init__.py"
Cohesion: 0.06
Nodes (34): build_forensic_pdf_report(), _compute_channel_anomaly_map(), create_viva_demo_presets(), encode_png_base64(), _extract_cpu_channels(), load_or_bootstrap_artifacts(), _read_image_preserving_metadata(), render_heatmap_rgb() (+26 more)

### Community 2 - "train_fixed_split.py"
Cohesion: 0.06
Nodes (21): _bootstrap_cpu_artifacts(), _allocate_balanced_indices(), build_patch_labels(), compute_boundary_ring_mask(), PatchScorer, sample_balanced_patch_indices(), _to_binary_2d_mask(), _TorchPatchMLP (+13 more)

### Community 3 - "stage1_c5_dino.py"
Cohesion: 0.08
Nodes (19): _adapt_cached_grid(), compute_c5_features_from_token_grid(), DINOv2PatchControl, _expected_grid_shape(), extract_c5_dino(), fit_dino_mahalanobis_stats(), _get_cached_dino(), _load_archive_cached() (+11 more)

### Community 4 - "cv2"
Cohesion: 0.07
Nodes (17): _box_mean(), _gray_guided_filter(), localize_edits(), rgb_guided_filter(), digest(), fetch(), main(), save_png() (+9 more)

### Community 5 - "argparse"
Cohesion: 0.08
Nodes (18): bin_aurocs(), evaluate_scores(), load_cache(), main(), pooled_scores(), bootstrap_auc(), compare_c2(), evaluate() (+10 more)

### Community 6 - "default.yaml"
Cohesion: 0.05
Nodes (41): evaluation, area_bins, bootstrap_resamples, gpu, batch_size, fp16, mlp_batch_size, mlp_epochs (+33 more)

### Community 7 - "stage1_c4_vae.py"
Cohesion: 0.11
Nodes (15): _adapt_cached_grid(), _build_feature_names(), _expected_grid_shape(), extract_c4_vae(), _get_cached_extractor(), _load_archive_cached(), _load_autoencoder(), load_cached_c4_features() (+7 more)

### Community 8 - "stage3_pooling.py"
Cohesion: 0.12
Nodes (13): _BasePooling, compute_patch_texture_weights(), _flatten_scores(), HybridMeanTopKPooling, make_pooler(), MaxPooling, MeanPooling, pool_patch_scores() (+5 more)

### Community 9 - "baselines/__init__.py"
Cohesion: 0.11
Nodes (11): _binarize_pred_mask(), compute_ap(), compute_auroc(), compute_iou(), compute_pixel_f1(), compute_tpr_at_fpr(), FrozenCLIPProbe, _record_field() (+3 more)

### Community 10 - "prepare_image_no_resample"
Cohesion: 0.10
Nodes (12): prepare_image_no_resample(), extract_c1_npr(), extract_c2_frequency(), extract_c3_noise(), align_mask_to_prepared(), channel_extractors(), load_c4_min_lpips_map(), main() (+4 more)

### Community 11 - "Stage5Calibrator"
Cohesion: 0.12
Nodes (4): _extract_covariate_values(), _scores_to_logits(), Stage5Calibrator, test_stage5_temperature_mondrian_abstention_and_triage()

### Community 12 - "load_rgb_image"
Cohesion: 0.16
Nodes (9): load_rgb_image(), apply_degradation(), apply_gaussian_blur(), apply_illumination_shift(), apply_jpeg_compression(), apply_mask_occlusion(), apply_rotation(), apply_sensor_noise() (+1 more)

### Community 13 - "extract_stage0_covariates"
Cohesion: 0.11
Nodes (9): _build_ijg_tables(), _compute_blockiness_ratio(), _compute_haar_noise_mad(), _contains_c2pa_marker(), _estimate_blind_jpeg_qf(), _extract_pil_metadata(), extract_stage0_covariates(), _scan_file_c2pa() (+1 more)

### Community 14 - "load_config"
Cohesion: 0.13
Nodes (8): analyze(), _get_c4_cache_path(), _get_models_dir(), health(), _lifespan(), _parse_optional_float(), _parse_optional_int(), load_config()

### Community 15 - "datasets.py"
Cohesion: 0.17
Nodes (10): _find_matching_file(), load_autosplice(), _load_binary_mask_from_path(), load_cocoglide(), load_controlled_edits(), _load_triplet_metadata_records(), _resolve_existing_path(), _strip_edit_suffix() (+2 more)

### Community 17 - "generate_controlled_edits.py"
Cohesion: 0.15
Nodes (9): _draw_shape_at_scale(), _enforce_exact_pixel_bounds(), generate_constrained_mask(), generate_controlled_edits(), load_inpaint_pipeline(), main(), parse_args(), prepare_image_no_resample() (+1 more)

### Community 18 - ".evaluate"
Cohesion: 0.16
Nodes (5): compute_npr_residual_map(), extract_global_npr_features(), NPRBaseline, run_npr(), _spatial_energy_to_prob_mask()

### Community 19 - ".evaluate"
Cohesion: 0.16
Nodes (6): AEROBLADEBaseline, _extract_c4_min_lpips_map(), _load_standalone_aeroblade_npz(), _pool_error_map(), run_aeroblade(), _upsample_anomaly_mask()

### Community 20 - "ndarray"
Cohesion: 0.14
Nodes (7): _decode_hf_image(), _decode_hf_mask(), _generate_fbm_field(), _make_target_area_mask(), _simulate_camera_bayer_photograph(), _synthesize_generative_content(), _to_binary_mask()

### Community 21 - "run_trufor"
Cohesion: 0.20
Nodes (3): compute_noiseprint_srm_anomaly(), run_trufor(), TruForBaseline

### Community 22 - "SampleRecord"
Cohesion: 0.22
Nodes (5): _load_records_from_cli(), main(), parse_args(), SampleRecord, split_by_source_image_id()

### Community 23 - "extract_features_batch"
Cohesion: 0.18
Nodes (5): _align_mask_no_resample(), build_arg_parser(), _discover_inputs(), extract_features_batch(), main()

### Community 24 - "_make_camera_like_image"
Cohesion: 0.17
Nodes (4): _make_camera_like_image(), test_cpu_latency_under_200ms(), test_fastapi_endpoints_streamlit_and_notebook(), test_gpu_channels_unavailable_cleanly()

### Community 25 - "build_local_camera_benchmark"
Cohesion: 0.27
Nodes (6): assign_area_bin(), build_local_camera_benchmark(), _save_and_record(), compute_mask_area_ratio(), load_opensdid_stream(), test_data_pipeline_split_isolation_bins_and_degradations()

### Community 26 - "json"
Cohesion: 0.29
Nodes (4): _load_records_from_cli(), main(), parse_args(), records_from_manifest()

### Community 27 - "_compute_dct_descriptors"
Cohesion: 0.29
Nodes (3): _compute_dct_descriptors(), _make_dct_basis(), _make_frequency_masks()

### Community 28 - "run_trufor.py"
Cohesion: 0.53
Nodes (3): _load_records_from_cli(), main(), parse_args()

## Knowledge Gaps
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SampleRecord` connect `SampleRecord` to `numpy`, `train_fixed_split.py`, `cv2`, `stage1_c4_vae.py`, `baselines/__init__.py`, `prepare_image_no_resample`, `load_rgb_image`, `datasets.py`, `test_pipeline.py`, `.evaluate`, `.evaluate`, `ndarray`, `run_trufor`, `build_local_camera_benchmark`, `json`, `run_trufor.py`?**
  _High betweenness centrality (0.053) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `run_experiments()` (e.g. with `.evaluate()` and `SampleRecord`) actually correct?**
  _`run_experiments()` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.06402293358815098 - nodes in this community are weakly interconnected._
- **Why does `run_experiments()` connect `numpy` to `train_fixed_split.py`, `cv2`, `stage1_c4_vae.py`, `stage3_pooling.py`, `baselines/__init__.py`, `prepare_image_no_resample`, `Stage5Calibrator`, `load_rgb_image`, `extract_stage0_covariates`, `.evaluate`, `.evaluate`, `run_trufor`, `SampleRecord`?**
  _High betweenness centrality (0.037) - this node is a cross-community bridge._
- **Are the 21 inferred relationships involving `SampleRecord` (e.g. with `FrozenCLIPProbe` and `_record_field()`) actually correct?**
  _`SampleRecord` has 21 INFERRED edges - model-reasoned connections that need verification._
- **Should `app/__init__.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05642080517190714 - nodes in this community are weakly interconnected._
- **Why does `Stage5Calibrator` connect `Stage5Calibrator` to `numpy`, `app/__init__.py`, `train_fixed_split.py`, `argparse`, `stage3_pooling.py`, `test_pipeline.py`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._