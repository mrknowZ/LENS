"""Real-data training experiment: image-level fusion probe on cached features.

Trains L2 logistic-regression probes on the TRAIN split and evaluates per-area-bin
AUROC on the TEST split (grouped-by-source splits taken from cache metadata), using:
  - CLIP ViT-L/14 frozen embeddings (768-d)
  - C4 SD-VAE patch reconstruction stats (pooled per patch map: mean / max / top5%)
  - their concatenation (fusion)

Purpose: test H3 (cue complementarity) with REAL OpenSDID features on this machine,
without raw images. Complements scripts/diagnose_local_caches.py (training-free view).

Usage:  python -m scripts.train_cached_fusion_probe
Output: outputs/diagnostics/cached_fusion_probe.json + printed table.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

FEATURES_DIR = Path("data") / "features"
OUT_DIR = Path("outputs/diagnostics")
BINS = ["1-2.5%", "2.5-5%", "5-10%", "10-20%", ">20%", "Overall"]


def pooled_block(patch_feats: np.ndarray) -> np.ndarray:
    """(N, P, D) -> (N, 3D): per-feature mean, max, and top-5% mean over patches."""
    means = patch_feats.mean(axis=1)
    maxs = patch_feats.max(axis=1)
    k = max(1, int(round(0.05 * patch_feats.shape[1])))
    tops = np.sort(patch_feats, axis=1)[:, -k:].mean(axis=1)
    return np.concatenate([means, maxs, tops], axis=1)


def bin_table(scores: np.ndarray, labels: np.ndarray, bins: np.ndarray) -> dict:
    neg = labels == 0
    out = {}
    for b in BINS:
        pos = (labels == 1) & (bins == b) if b != "Overall" else labels == 1
        if pos.sum() == 0 or neg.sum() == 0:
            out[b] = None
            continue
        y = np.concatenate([np.ones(int(pos.sum())), np.zeros(int(neg.sum()))])
        s = np.concatenate([scores[pos], scores[neg]])
        out[b] = float(roc_auc_score(y, s))
    return out


def main() -> int:
    clip = np.load(FEATURES_DIR / "clip_embeddings.npz", allow_pickle=True)
    c4 = np.load(FEATURES_DIR / "c4_vae_features.npz", allow_pickle=True)

    ids = c4["sample_ids"].astype(str)
    splits = c4["meta_splits"].astype(str)
    labels = c4["meta_labels"].astype(int)
    bins = c4["meta_area_bins"].astype(str)

    # Align CLIP rows to the C4 cache order (identical sample_id sets, verified earlier).
    clip_ids = clip["sample_ids"].astype(str)
    row = {sid: i for i, sid in enumerate(clip_ids)}
    clip_emb = clip["embeddings"].astype(np.float64)[[row[s] for s in ids]]

    c4_block = pooled_block(c4["features"].astype(np.float64))  # (800, 24)

    train, test = splits == "train", splits == "test"
    results = {}
    for tag, X in (
        ("CLIP only", clip_emb),
        ("C4 pooled only", c4_block),
        ("CLIP + C4 fusion", np.concatenate([clip_emb, c4_block], axis=1)),
    ):
        scaler = StandardScaler().fit(X[train])
        clf = LogisticRegression(max_iter=3000, C=1.0).fit(scaler.transform(X[train]), labels[train])
        scores = clf.decision_function(scaler.transform(X[test]))
        table = bin_table(scores, labels[test], bins[test])
        results[tag] = table
        print(f"\n{tag}  (train n={int(train.sum())}, test n={int(test.sum())})")
        for b in BINS:
            print("  %8s: %s" % (b, "%.3f" % table[b] if table[b] is not None else "n/a"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cached_fusion_probe.json").write_text(json.dumps(results, indent=2))
    print("\nsaved -> outputs/diagnostics/cached_fusion_probe.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
