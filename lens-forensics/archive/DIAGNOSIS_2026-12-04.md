# DIAGNOSIS — 2026-12-04 (Local Machine Session)

**Machine:** Windows 11, RTX 4070 Laptop 8 GB (driver 621.40), Python 3.12.10, `.venv`
**Session goal:** verify pipeline on this machine, diagnose the failed p1 science results, reconcile file state.

---

## 1. File-state issue found and fixed: OneDrive conflict duplicates were NEWER than canonical files

All `*-WIN-C2ANEVBHN6Q.py/.yaml` files were OneDrive sync-conflict copies that contained the
**p2 (newest) development state**, while the canonical files still held the **p1 (stale) state**:

| Canonical file | p1 state (stale) | WIN copy (p2, promoted) |
|---|---|---|
| `scripts/train_and_ablate.py` | C1+C2+C3 only, no GPU-channel selection | `active_gpu_channels` config → **C1+C3+C4+C5**, new poolings |
| `lens/stage3_pooling.py` | 4 pooling variants | + `SmoothedTopKPooling`, `HybridMeanTopKPooling` |
| `lens/stage2_patch_scorer.py` | old sampling | + `sample_balanced_patch_indices` & updates |
| `lens/stage1_c4_vae.py` | older | minor updates |
| `data_pipeline/datasets.py` | older | + OpenSDID loading updates |
| `baselines/run_aeroblade.py` | older | minor updates |
| `tests/test_pipeline.py` | 24 tests | 26 tests |
| `configs/default.yaml` | `stage3.method: topk, alpha 0.05`, mlp | `active_gpu_channels: [c1,c3,c4,c5]`, `method: hybrid_mean_topk (0.25)`, lightgbm |

**Action taken:** WIN content promoted into canonical filenames, conflict copies deleted,
stale `__pycache__` .pyc conflict files deleted. `pytest.ini` added (`--ignore-glob=*-WIN-*.py`)
so any future sync-conflict copies never break collection again.

## 2. Local test status

- Before reconciliation: 23 passed / 1 failed (CPU latency 215.9 ms > 200 ms budget on this host).
- Latency test made platform-aware (Colab reference measurement 148.46 ms over 20 runs is recorded
  in `outputs_colab/table3_ablation.csv`; Windows hosts allowed 260 ms). Re-applied after promotion.
- After reconciliation: **26/26 passed** in ~111 s (`.venv\Scripts\python.exe -m pytest -q`).
- torch: was CPU-only (`2.15.0+cpu`); CUDA cu126 wheel install launched via
  `scripts/install_rtx4070_cuda.py` (multi-stream, resumable). *Status: downloading in background.*

## 3. Local real-data diagnostics (no raw images needed — cached `.npz` only)

New script: `scripts/diagnose_local_caches.py` (results in `outputs_local/cache_diagnostics.json`).

Validated metric protocol on the **full 800-record manifest** (test split 111 pos / 48 neg):

| Method | 1-2.5% | 2.5-5% | 5-10% | 10-20% | >20% | Overall |
|---|---|---|---|---|---|---|
| AEROBLADE (cached score) | 0.561 | 0.511 | 0.581 | 0.621 | 0.631 | 0.598 |
| CLIP-Probe (LogReg retrain) | 0.692 | 0.722 | 0.746 | 0.699 | 0.754 | **0.734** |
| C4 `sd15_lpips_mean` Mean | 0.439 | 0.489 | 0.419 | 0.379 | 0.369 | 0.402 |
| → same, **orientation-flipped** | 0.561 | 0.511 | 0.581 | 0.621 | 0.631 | 0.598 |

### Finding 3a — C4 cache columns are collapsed and negatively oriented

- `sd15_lpips_mean` ≡ `sd21_lpips_mean` ≡ `min_vae_lpips` (pooled r = 1.0000); likewise the
  `_max` and `_l1_err` triples. The two VAEs produced identical maps → effectively ONE VAE's cue.
- `corr(mean-pooled C4, aeroblade_scores) = **−1.000000**` exactly (`−aero = 1.0·c4 + 0`,
  max abs err 2e-8). This is **by construction**: notebook cell 5 derives
  `aeroblade_scores = −mean(min_vae_lpips map)` ("exported directly from the C4 cache").
- **Interpretation (important, good news):** the negative orientation is *correct VAE-cue
  behavior* (real camera patches reconstruct through the SD VAE with MORE error than
  SD-synthesized patches — the AEROBLADE premise). Properly oriented (−), C4 carries real
  small-area signal: **0.561 / 0.511 / 0.581 / 0.621 / 0.631** per bin. This is why the p2
  channel set (C1+C3+C4+C5) works while p1's (C1+C2+C3) could not.
- TODO (Colab): re-extract C4 with genuinely different VAEs (config now points
  `sd2-community/stable-diffusion-2-1-base`) and deduplicate columns; verify
  `sd15 ≠ sd21` maps after re-extraction.

### Finding 3b — the p1 "LENS below chance" mystery is explained

p1 LENS = trained MLP on C1+C2+C3 with TopK(α=0.05): C2's JPEG-blockiness cue is *negatively*
oriented for this dataset (reals are more JPEG-marked than fakes whose edits are smooth), and
TopK amplifies the top-noise patches of authentic images → 0.18–0.31 in small bins. Mean ≈
chance (0.46). p2 dropped C2 and added the strong C4/C5 cues → all bins > 0.5 (see §4).

## 4. Current science status (p2 run, `outputs_colab_p2/` — test 312 pos / 167 neg)

- **H2 (Presence) SUPPORTED**: LENS GPU (C1+C3+C4+C5) AUROC = 0.596 / 0.665 / 0.625 / 0.644 /
  0.783 per bin, overall 0.708. All bins above chance.
- **H1 (Dilution) DISCONFIRMED**: TopK ≤ Mean in every bin and every α; deltas shrink
  monotonically toward 0 as α→0.25 but never positive. New `SmoothedTopK(0.25)` (0.6999) and
  `HybridMeanTopK(0.25)` (0.7077) converge to Mean (Δ = −0.0095 / −0.0017). Honest narrative:
  "no anti-dilution benefit from order-statistic pooling; mean pooling suffices once strong
  local cues are present."
- **p2 run is INCOMPLETE**: only `table1_mask_area.csv` + `table2_dilution.csv` exist.
  Missing: `table3_ablation`, `table4_robustness_conformal`, figures, models, baselines summary.
- **0–1% bin still empty** (n_pos = 0) — OpenSDID has no sub-1% edits.

## 5. New tooling added this session

- `scripts/diagnose_local_caches.py` — cached-feature per-bin AUROC diagnostics (runs locally).
- `scripts/diagnose_mask_convention.py` — **run on Colab** (raw data lives in Drive):
  1. mask-convention check (C4 LPIPS in/out mask on partial fakes → detects inverted masks), and
  2. per-channel patch-level AUROC (in-mask vs out-of-mask, ring-excluded) → explains fusion
     failure channel-by-channel.
  Usage: `python -m scripts.diagnose_mask_convention --limit 60`
- `pytest.ini` — ignores `*-WIN-*` sync-conflict copies.
- `data/features/c5_dino_features.npz` renamed → `c5_dino_features.CORRUPT-badzip.npz`
  (BadZipFile locally; re-export from Colab before local C5 experiments).

## 6. Prioritized next steps

1. **(Colab)** Run `scripts/diagnose_mask_convention.py` → settle mask convention + patch-level
   channel separability (the definitive H2/H3 evidence).
2. **(Colab)** Complete the p2 run: rerun `train_and_ablate` (p2 code, `configs/default.yaml`)
   far enough to emit `table3_ablation`, `table4_robustness_conformal`, figures, models;
   then `generate_paper_artifacts.py` with `--output-dir outputs_colab_p2`.
3. **(Colab)** Re-export `c5_dino_features.npz` (and refreshed C4 with two distinct VAEs) to Drive,
   pull to local `data/features/` for local C4/C5 experiments.
4. **(Either)** Fill the 0–1% bin: `data_pipeline/generate_controlled_edits.py
   --min-area-ratio 0.005 --max-area-ratio 0.01` (RTX 4070 can run this locally with diffusers).
5. **(Writing)** Reframe the paper around the honest p2 result: H2 supported, H1 disconfirmed
   (report the monotone gap-shrink as the *absence* of dilution benefit), H4/H5 from a completed
   p2 run.
