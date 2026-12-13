import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.evaluate_fixed_split import bootstrap_auc
from scripts.train_fixed_split import check_splits


def test_split_guard_normalizes_padded_ids():
    records = [
        SimpleNamespace(sample_id="a", source_image_id="001", split="train"),
        SimpleNamespace(sample_id="b", source_image_id="1", split="test"),
    ]
    with pytest.raises(ValueError, match="crosses splits"):
        check_splits(records)


def test_paired_bootstrap_handles_ties_and_identical_models():
    scores = np.array([[0, 0, 1], [1, 1, 1], [2, 2, 1]])
    draws = bootstrap_auc(scores, np.array([0, 1, 1]))
    np.testing.assert_allclose(draws[:, :2], 1)
    np.testing.assert_allclose(draws[:, 2], .5)


def test_expanded_gui_matches_held_out_scores():
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    folder = root / "outputs/expanded"
    manifest = root / "data/expanded/manifest.json"
    if not manifest.exists() or not (folder / "evaluation.json").exists():
        pytest.skip("Requires the expanded research run")
    rows = json.loads(manifest.read_text())
    with np.load(folder / "scores.npz") as data:
        saved = dict(zip(data["ids"], data["C2"]))
    app = AppTest.from_file(str(root / "app/streamlit_app.py")).run(timeout=30)
    for label in ("Unaltered", "AI-Edited", "Fully AI-Generated"):
        app.selectbox[0].select(label).run(timeout=30)
        assert not app.exception
        sample = next(row for row in rows if row["split"] == "test" and "shard" in row
                      and row["triage_class"] == label and
                      (label != "AI-Edited" or row["mask_area_ratio"] <= .05))
        assert app.metric[-1].value == f"{saved[sample['sample_id']]:.5f}"
