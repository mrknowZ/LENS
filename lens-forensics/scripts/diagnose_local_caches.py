"""Local cache diagnostics: image-level AUROC per area bin from cached .npz features.

Runs entirely on cached features (no raw images required), so it can execute on the
local machine. Purpose: discriminate between
  (H-feat) the cues themselves carry no small-area signal on OpenSDID, vs
  (H-pool) pooling (TopK) amplifies false-positive texture patches, vs
  (H-train) the trained scorer (Stage 2 fusion) is the failure point.

Protocol mirrors scripts/train_and_ablate.py Table 1:
  - test split only (per-cache meta_splits)
  - negatives = ALL test-split label==0 records
  - positives = test-split label==1 records inside the area bin
  - AUROC with bootstrap-free point estimates (fast local mode)

Usage (from lens-forensics/):
    python -m scripts.diagnose_local_caches
    python -m scripts.diagnose_local_caches --splits test train
    python -m scripts.diagnose_local_caches --no-clip
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

FEATURES_DIR = Path("data") / "features"
AREA_BINS = ["1-2.5%", "2.5-5%", "5-10%", "10-20%", ">20%", "Overall"]


def load_cache(name: str) -> dict:
    return np.load(FEATURES_DIR / name, allow_pickle=True)


def pooled_scores(patch_feats: np.ndarray, feature_col: int, pooling: str, alpha: float = 0.05) -> np.ndarray:
    """Pool (N, P, D) patch features down the patch axis using column feature_col."""
    x = patch_feats[:, :, feature_col].astype(np.float64)  # (N, P)
    if pooling == "mean":
        return x.mean(axis=1)
    if pooling == "max":
        return x.max(axis=1)
    if pooling == "topk":
        k = max(1, int(round(alpha * x.shape[1])))
        part = np.sort(x, axis=1)[:, -k:]
        return part.mean(axis=1)
    raise ValueError(f"unknown pooling {pooling}")


def bin_aurocs(scores: np.ndarray, labels: np.ndarray, bins: np.ndarray, bin_list) -> dict:
    """AUROC per area bin; negatives are all label==0 records of the split."""
    neg_mask = labels == 0
    out = {}
    for b in bin_list:
        pos_mask = (labels == 1) & (bins == b) if b != "Overall" else labels == 1
        n_pos, n_neg = int(pos_mask.sum()), int(neg_mask.sum())
        if n_pos == 0 or n_neg == 0:
            out[b] = {"n_pos": n_pos, "n_neg": n_neg, "auroc": None}
            continue
        y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
        s = np.concatenate([scores[pos_mask], scores[neg_mask]])
        out[b] = {"n_pos": n_pos, "n_neg": n_neg, "auroc": float(roc_auc_score(y, s))}
    return out


def evaluate_scores(tag: str, scores: np.ndarray, labels: np.ndarray, bins: np.ndarray, split: str, results: dict) -> None:
    res = bin_aurocs(scores, labels, bins, AREA_BINS)
    results.setdefault(split, {})[tag] = res
    cells = "  ".join(
        f"{b}:{('%.3f' % r['auroc']) if r['auroc'] is not None else '  n/a'}" for b, r in res.items()
    )
    print(f"  [{split:>5}] {tag:<28} {cells}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose cached channels per area bin (no raw images needed).")
    parser.add_argument("--splits", nargs="+", default=["test"], choices=["train", "cal", "test"])
    parser.add_argument("--no-clip", action="store_true", help="Skip the trained CLIP LogReg probe.")
    parser.add_argument("--topk-alphas", nargs="+", type=float, default=[0.01, 0.05, 0.10])
    args = parser.parse_args()

    c4 = load_cache("c4_vae_features.npz")
    aero = load_cache("aeroblade_scores.npz")
    feat_names = [str(n) for n in c4["feature_names"]]
    splits_cache = c4["meta_splits"].astype(str)
    labels_cache = c4["meta_labels"].astype(int)
    bins_cache = c4["meta_area_bins"].astype(str)

    # --- sanity: cache metadata must agree with the dataset manifest ---
    manifest = json.loads((FEATURES_DIR / "dataset_manifest.json").read_text())
    man_by_id = {r["sample_id"]: r for r in manifest}
    mism = sum(
        1 for sid, lab, sp in zip(c4["sample_ids"].astype(str), labels_cache, splits_cache)
        if sid in man_by_id and (man_by_id[sid]["label"] != lab or man_by_id[sid]["split"] != sp)
    )
    print(f"metadata mismatches cache vs manifest: {mism} / {len(manifest)}")

    results: dict = {}
    for split in args.splits:
        sel = splits_cache == split
        labels, bins = labels_cache[sel], bins_cache[sel]
        n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
        print(f"\nsplit={split}: n={sel.sum()} pos={n_pos} neg={n_neg}")
        print(f"  (pos bins: " + ", ".join(f"{b}:{int(((labels==1)&(bins==b)).sum())}" for b in AREA_BINS[:-1]) + ")")

        # --- AEROBLADE (training-free baseline; validates the metric protocol) ---
        aero_scores = aero["scores"][sel].astype(np.float64)
        evaluate_scores("AEROBLADE(score)", aero_scores, labels, bins, split, results)

        # --- C4 VAE-LPIPS under different poolings (primary cue = sd15_lpips_mean) ---
        c4_feats = c4["features"][sel]
        primary = feat_names.index("sd15_lpips_mean")
        evaluate_scores("C4 sd15_lpips Mean", pooled_scores(c4_feats, primary, "mean"), labels, bins, split, results)
        evaluate_scores("C4 sd15_lpips Max", pooled_scores(c4_feats, primary, "max"), labels, bins, split, results)
        for a in args.topk_alphas:
            evaluate_scores(
                f"C4 sd15_lpips TopK(a={a})",
                pooled_scores(c4_feats, primary, "topk", a),
                labels, bins, split, results,
            )
        # alternate C4 columns under Mean / TopK(0.05)
        for name in ["sd21_lpips_mean", "min_vae_lpips", "sd15_l1_err"]:
            col = feat_names.index(name)
            evaluate_scores(f"C4 {name} Mean", pooled_scores(c4_feats, col, "mean"), labels, bins, split, results)
            evaluate_scores(f"C4 {name} TopK(0.05)", pooled_scores(c4_feats, col, "topk", 0.05), labels, bins, split, results)

        # --- CLIP LogReg probe (trained per split-grouped protocol on this split's train side) ---
        if not args.no_clip and split == "test":
            clip = load_cache("clip_embeddings.npz")
            emb = clip["embeddings"].astype(np.float64)
            ids = clip["sample_ids"].astype(str)
            id_to_row = {sid: i for i, sid in enumerate(ids)}
            tr_sel = splits_cache == "train"
            tr_rows = np.array([id_to_row[s] for s in c4["sample_ids"][tr_sel].astype(str)])
            te_rows = np.array([id_to_row[s] for s in c4["sample_ids"][sel].astype(str)])
            scaler = StandardScaler().fit(emb[tr_rows])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(emb[tr_rows]), labels_cache[tr_sel])
            clip_scores = clf.decision_function(scaler.transform(emb[te_rows]))
            evaluate_scores("CLIP-Probe (LogReg retrain)", clip_scores, labels, bins, split, results)

    out_path = Path("outputs/diagnostics") / "cache_diagnostics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
