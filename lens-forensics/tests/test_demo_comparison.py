import base64
import hashlib
import io
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.demo import ROOT, ComparisonUnavailable, analyze, app, compare, maskclip_model


def test_analyze_reports_unavailable_comparison_as_service_error(monkeypatch):
    def unavailable(_data):
        raise ComparisonUnavailable("MaskCLIP requires an available CUDA GPU.")

    monkeypatch.setattr("app.demo.compare", unavailable)
    with TestClient(app) as client:
        result = client.post("/analyze", files={"file": ("image.png", b"image", "image/png")})
    assert result.status_code == 503
    assert result.json()["detail"] == "MaskCLIP requires an available CUDA GPU."


def test_comparison_preserves_scores_for_same_clean_input():
    maskclip_eval = pytest.importorskip("scripts.evaluate_maskclip")
    from scripts.evaluate_robustness import record_path

    output = ROOT / "outputs"
    manifest = ROOT / "data/expanded/manifest.json"
    predictions = output / "maskclip/predictions.jsonl"
    metrics = output / "presentation_comparison/metrics.json"
    if not torch.cuda.is_available() or not all(path.exists() for path in (
        maskclip_eval.CHECKPOINT, maskclip_eval.SOURCE / "model/MaskCLIP.py", manifest, predictions, metrics,
        ROOT / "data/weights/clip", output / "gpu5000/models.joblib",
        output / "expanded/c2.pkl", output / "expanded/metrics.json",
    )):
        pytest.skip("Local CUDA and comparison artifacts are required")

    with predictions.open() as saved:
        prediction = json.loads(next(saved))
    assert prediction["condition"] == "clean"
    row = next(row for row in json.loads(manifest.read_text()) if row["sample_id"] == prediction["id"])
    sample = record_path(row)
    if not sample.is_file():
        pytest.skip("The original OpenSDID sample is unavailable")
    raw = sample.read_bytes()
    response = compare(raw)
    lens, maskclip = response["LENS"], response["MaskCLIP"]
    legacy = analyze(raw)
    assert lens["score"] == legacy["score"]
    assert lens["components"] == legacy["components"]
    fast_score, _ = maskclip_eval.predict_classification(maskclip_model(), raw)
    assert maskclip["score"] == pytest.approx(fast_score, abs=1e-6)
    assert maskclip["score"] == pytest.approx(prediction["score"], abs=1e-6)
    assert lens["explain"]["input"] == maskclip["explain"]["input"]
    assert lens["explain"]["input"]["sha256"] == hashlib.sha256(raw).hexdigest()

    settings = json.loads(metrics.read_text())
    for model in ("LENS", "MaskCLIP"):
        result = response[model]
        assert result["threshold"] == settings["thresholds"][model]
        assert result["flagged"] == (result["score"] >= result["threshold"])
    assert response["policy"]["calibration_n"] == settings["calibration"]["n"]
    assert response["policy"]["target_fpr"] == 0.05

    details = maskclip["explain"]
    for name, size in (
        ("resized_input", (512, 512)), ("encoder_input", (224, 224)),
        ("mask_heatmap", (512, 512)), ("mask_overlay", (512, 512)),
    ):
        encoded = details["images"][name]
        assert encoded.startswith("data:image/png;base64,")
        with Image.open(io.BytesIO(base64.b64decode(encoded.split(",", 1)[1]))) as preview:
            assert (preview.format, preview.size) == ("PNG", size)
            preview.verify()
    cls = details["cls"]
    assert cls["layers"] == [2, 4, 8, 12, 16, 20, 23]
    assert cls["dimensions"] == 1024
    assert len(cls["norms"]) == 7 and np.isfinite(cls["norms"]).all()
    assert np.shape(cls["preview"]) == (7, 8) and np.isfinite(cls["preview"]).all()
    embedding = details["embedding"]
    assert embedding["dimensions"] == 768
    assert len(embedding["preview"]) == 32 and np.isfinite(embedding["preview"]).all()
    assert np.isfinite(embedding["norm"]) and embedding["norm"] > 0
    real, fake = details["classes"]["real"], details["classes"]["fake"]
    assert np.isfinite([real["logit"], fake["logit"]]).all()
    assert real["probability"] + fake["probability"] == pytest.approx(1)
    assert fake["probability"] == pytest.approx(maskclip["score"], abs=1e-6)
    assert details["timings"]["total"] > 0
