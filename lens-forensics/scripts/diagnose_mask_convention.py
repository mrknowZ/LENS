"""Diagnose (a) OpenSDID mask convention and (b) per-channel patch-level separability.

Run where the raw dataset lives (e.g. Google Drive in Colab):

    python -m scripts.diagnose_mask_convention --limit 60
    python -m scripts.diagnose_mask_convention --limit 120 --splits train cal test

Answers two questions that the cached-only diagnostics cannot:

1. MASK CONVENTION — do stored masks mark the SD-edited region or the authentic
   region? For SD-inpainted fakes, edited patches reconstruct through the SD VAE
   with LOWER error than camera patches (AEROBLADE premise). So per image we
   compare mean min-VAE LPIPS (from the C4 cache) inside vs outside the stored
   mask on partial fakes. ``inside < outside`` -> mask marks the EDIT (correct).
   ``inside > outside`` -> mask marks the REAL region (INVERTED labels).
   As a cue-free fallback we also compare SRM residual variance (C3) in/out.

2. PATCH-LEVEL SEPARABILITY — why does Stage 2 fusion (C1+C2+C3) score at
   chance while single channels beat it? For every channel we compute the
   patch-level AUROC of each feature between in-mask (y=1) and out-of-mask
   (y=0) patches with the preregistered boundary-ring exclusion, and report the
   best feature per channel together with its orientation sign. A channel whose
   best patch-AUC is ~0.5 contributes only noise to a 93-feature fusion.

Outputs a printed table and JSON at outputs/diagnostics/mask_convention_report.json.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.datasets import SampleRecord
from lens import prepare_image_no_resample
from lens.stage0_covariates import extract_stage0_covariates
from lens.stage1_c1_npr import extract_c1_npr
from lens.stage1_c2_frequency import extract_c2_frequency
from lens.stage1_c3_noise import extract_c3_noise
from lens.stage2_patch_scorer import build_patch_labels

FEATURES_DIR = PROJECT_ROOT / "data" / "features"


def align_mask_to_prepared(mask: np.ndarray, target_hw, patch_size: int = 8) -> np.ndarray:
    """Center-pad-or-crop a 2D mask exactly like prepare_image_no_resample (pad with 0)."""
    m = mask.astype(np.uint8)
    th, tw = target_hw
    h, w = m.shape[:2]
    if h > th:
        top = (h - th) // 2
        m = m[top : top + th, :]
    elif h < th:
        pad_top = (th - h) // 2
        pad_bot = th - h - pad_top
        m = np.pad(m, ((pad_top, pad_bot), (0, 0)), mode="constant")
    h, w = m.shape[:2]
    if w > tw:
        left = (w - tw) // 2
        m = m[:, left : left + tw]
    elif w < tw:
        pad_left = (tw - w) // 2
        pad_right = tw - w - pad_left
        m = np.pad(m, ((0, 0), (pad_left, pad_right)), mode="constant")
    pad_h = (patch_size - (m.shape[0] % patch_size)) % patch_size
    pad_w = (patch_size - (m.shape[1] % patch_size)) % patch_size
    if pad_h or pad_w:
        m = np.pad(m, ((0, pad_h), (0, pad_w)), mode="constant")
    return m


def records_from_manifest(manifest_path: Path, path_prefix: str = "") -> list:
    raw = json.loads(manifest_path.read_text())
    recs = []

    def remap(p):
        if p and path_prefix:
            return p.replace("/content/drive/MyDrive", path_prefix).replace("/", "\\")
        return p

    for r in raw:
        recs.append(
            SampleRecord(
                sample_id=r["sample_id"],
                source_image_id=r["source_image_id"],
                image_path=remap(r.get("image_path")),
                mask_path=remap(r.get("mask_path")),
                label=int(r["label"]),
                triage_class=r.get("triage_class", ""),
                mask_area_ratio=float(r.get("mask_area_ratio", 0.0) or 0.0),
                area_bin=r.get("area_bin", "none"),
                generator=r.get("generator", ""),
                dataset_name=r.get("dataset_name", ""),
                split=r.get("split"),
            )
        )
    return recs


def load_c4_min_lpips_map(sample_id: str) -> np.ndarray:
    """Per-patch min-VAE LPIPS map (4096,) from the C4 cache, or None."""
    cache_path = FEATURES_DIR / "c4_vae_features.npz"
    if not cache_path.is_file():
        return None
    with np.load(cache_path, allow_pickle=True) as z:
        ids = z["sample_ids"].astype(str)
        hit = np.where(ids == sample_id)[0]
        if hit.size == 0:
            return None
        names = [str(n) for n in z["feature_names"]]
        col = names.index("min_vae_lpips")
        feats = z["features"][int(hit[0])]  # (4096, D)
        return feats[:, col].astype(np.float64)


def channel_extractors(jpeg_qf: float):
    """Name -> (callable(image)->(N,D) features, feature_names)."""
    c2 = lambda img, ps=8: extract_c2_frequency(img, patch_size=ps, jpeg_qf=jpeg_qf)
    return {
        "C1_npr": extract_c1_npr,
        "C2_dct": c2,
        "C3_srm": extract_c3_noise,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mask-convention + patch-separability diagnostics.")
    parser.add_argument("--manifest", type=Path, default=FEATURES_DIR / "dataset_manifest.json")
    parser.add_argument(
        "--path-prefix",
        default="",
        help="Replace the leading /content/drive/MyDrive with this local path (e.g. 'G:\\My Drive' on Windows).",
    )
    parser.add_argument("--limit", type=int, default=60, help="Max edited records to evaluate.")
    parser.add_argument("--splits", nargs="+", default=["train", "cal", "test"])
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--ring-radius", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    recs = records_from_manifest(args.manifest, path_prefix=args.path_prefix)
    edited = [
        r for r in recs
        if r.label == 1
        and (r.split in args.splits)
        and r.mask_path is not None
        and Path(r.mask_path).is_file()
        and r.triage_class != "Fully AI-Generated"  # partial fakes only: in/out comparison is meaningful
    ]
    if not edited:
        print("No partial edited records with mask files found for the requested splits.")
        return 1
    rng = np.random.default_rng(args.seed)
    rng.shuffle(edited)
    edited = edited[: args.limit]
    print(f"Evaluating {len(edited)} partial-fake records across splits {args.splits}\n")

    # ---------- Experiment 1: mask convention ----------
    in_out = defaultdict(list)  # channel -> list[(mean_inside, mean_outside)]
    for rec in edited:
        img = prepare_image_no_resample(rec.load_image(), target_size=512, patch_size=args.patch_size)[0]
        mask = align_mask_to_prepared(
            rec.load_mask(shape=rec.load_image().shape[:2]), img.shape[:2], args.patch_size
        )
        inside = mask.astype(bool)
        if inside.all() or not inside.any():
            continue
        c4_map = load_c4_min_lpips_map(rec.sample_id)
        if c4_map is not None:
            gh, gw = img.shape[0] // args.patch_size, img.shape[1] // args.patch_size
            mask_grid = mask[: gh * args.patch_size, : gw * args.patch_size]
            grid = mask_grid.reshape(gh, args.patch_size, gw, args.patch_size).mean(axis=(1, 3))
            sel_in, sel_out = grid >= 0.5, grid == 0.0
            if sel_in.any() and sel_out.any():
                c4_grid = c4_map.reshape(gh, gw)
                in_out["C4_min_vae_lpips"].append((float(c4_grid[sel_in].mean()), float(c4_grid[sel_out].mean())))
        c3 = extract_c3_noise(img, patch_size=args.patch_size)
        var_col = 0  # srm_2nd_hv_variance
        c3_grid = c3["features"][:, var_col].reshape(gh, gw)
        in_out["C3_srm_variance"].append((float(c3_grid[sel_in].mean()), float(c3_grid[sel_out].mean())))

    report_exp1: dict = {}
    n = len(in_out.get("C4_min_vae_lpips", in_out.get("C3_srm_variance", [])))
    print(f"=== Experiment 1: mask convention (n={n} partial fakes) ===")
    for ch, pairs in in_out.items():
        ins = np.array([p[0] for p in pairs])
        outs = np.array([p[1] for p in pairs])
        frac_inside_lower = float((ins < outs).mean())
        verdict = (
            "mask marks the SD-EDITED region (correct convention)"
            if frac_inside_lower > 0.5
            else "mask marks the REAL region -> PATCH LABELS INVERTED"
        )
        if ch == "C3_srm_variance":
            # SD edits are smoother -> LOWER SRM variance expected inside if convention correct.
            verdict = (
                "consistent with mask=EDIT (inside smoother)"
                if frac_inside_lower > 0.5
                else "consistent with mask=REAL (inside rougher) -> labels possibly inverted"
            )
        print(f"  {ch:<18} inside={ins.mean():.5f}  outside={outs.mean():.5f}  "
              f"P(inside<outside)={frac_inside_lower:.2f}  ->  {verdict}")
        report_exp1[ch] = {
            "mean_inside": float(ins.mean()),
            "mean_outside": float(outs.mean()),
            "frac_inside_lower": frac_inside_lower,
            "verdict": verdict,
        }

    # ---------- Experiment 2: patch-level separability per channel ----------
    print(f"\n=== Experiment 2: patch-level AUROC (y=1 in-mask vs y=0 out-of-mask, ring r={args.ring_radius} excluded) ===")
    per_feature_scores: dict = defaultdict(lambda: ([], []))  # name -> (scores, labels)
    for rec in edited:
        img = prepare_image_no_resample(rec.load_image(), target_size=512, patch_size=args.patch_size)[0]
        mask = align_mask_to_prepared(
            rec.load_mask(shape=rec.load_image().shape[:2]), img.shape[:2], args.patch_size
        )
        labels = build_patch_labels(
            mask, patch_size=args.patch_size, boundary_ring_radius=args.ring_radius
        )
        valid = labels != -1
        if labels[valid].sum() == 0 or (labels[valid] == 0).sum() == 0:
            continue
        cov = extract_stage0_covariates(img, config={"stage0_covariates": {}})
        extractors = channel_extractors(jpeg_qf=float(cov.jpeg_qf))
        for ch_name, fn in extractors.items():
            res = fn(img, patch_size=args.patch_size) if ch_name != "C2_dct" else extract_c2_frequency(
                img, patch_size=args.patch_size, jpeg_qf=float(cov.jpeg_qf)
            )
            feats = np.asarray(res["features"], dtype=np.float64)
            names = list(res["feature_names"])
            s, y = per_feature_scores[ch_name]
            s.append(feats[valid])
            y.append(labels[valid])
        c4_map_full = load_c4_min_lpips_map(rec.sample_id)
        if c4_map_full is not None:
            s, y = per_feature_scores["C4_min_vae_lpips"]
            s.append(c4_map_full[valid][:, None])
            y.append(labels[valid])

    report_exp2: dict = {}
    for ch_name, (s_parts, y_parts) in per_feature_scores.items():
        X = np.concatenate(s_parts, axis=0)
        y = np.concatenate(y_parts, axis=0)
        if np.unique(y).size < 2:
            continue
        aucs = []
        for j in range(X.shape[1]):
            col = X[:, j]
            if np.std(col) < 1e-12:
                continue
            aucs.append(roc_auc_score(y, col))
        if not aucs:
            continue
        aucs_arr = np.array(aucs)
        best_idx = int(np.argmax(np.abs(aucs_arr - 0.5)))
        best_auc = float(aucs_arr[best_idx])
        orientation = "higher=fake" if best_auc > 0.5 else "lower=fake (INVERTED orientation)"
        print(f"  {ch_name:<18} n_patches={y.size:>7}  best_patch_AUC={max(best_auc, 1-best_auc):.3f}  "
              f"(raw {best_auc:.3f}, {orientation})")
        report_exp2[ch_name] = {
            "n_patches": int(y.size),
            "best_patch_auc_raw": best_auc,
            "best_patch_auc_abs": float(max(best_auc, 1 - best_auc)),
            "orientation": orientation,
            "all_feature_aucs": [float(a) for a in aucs],
        }

    out_dir = PROJECT_ROOT / "outputs/diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mask_convention_report.json"
    out_path.write_text(json.dumps({"mask_convention": report_exp1, "patch_separability": report_exp2}, indent=2))
    print(f"\nsaved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
