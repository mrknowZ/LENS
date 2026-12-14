import base64
import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from app.demo import ROOT, analyze, models
from lens.stage1_c2_frequency import FEATURE_NAMES


def test_explain_uses_the_actual_features_and_preserves_scores():
    sample = ROOT / "data/expanded/entire_sd15_fake_000000060892.jpg.png"
    required = [
        sample,
        ROOT / "data/weights/clip",
        ROOT / "outputs/gpu5000/models.joblib",
        ROOT / "outputs/expanded/c2.pkl",
        ROOT / "outputs/expanded/metrics.json",
    ]
    if not all(path.exists() for path in required):
        pytest.skip("Local demo models or expanded data are unavailable")
    try:
        models()
    except OSError as exc:
        pytest.skip(f"Local pretrained encoder artifacts are unavailable: {exc}")

    with Image.open(sample) as image, io.BytesIO() as buffer:
        # Odd dimensions exercise the C2 padding and distinguish its geometry from the encoder canvas.
        image.crop((0, 0, 83, 71)).save(buffer, format="PNG")
        data = buffer.getvalue()

    explained = analyze(data, explain=True)
    details = explained.pop("explain")
    assert explained == analyze(data)
    assert details["input"] == dict(width=83, height=71, format="PNG",
                                    sha256=hashlib.sha256(data).hexdigest(), exif_present=False)

    assert details["c2"]["grid_shape"] == [9, 11]
    assert details["c2"]["patch_size"] == 8
    assert details["c2"]["patch_count"] == 99
    assert details["c2"]["feature_names"] == FEATURE_NAMES
    assert details["c2"]["feature_count"] == len(FEATURE_NAMES)
    assert len(details["c2"]["feature_means"]) == len(FEATURE_NAMES)
    assert np.isfinite(details["c2"]["feature_means"]).all()

    sizes = dict(input=(83, 71), encoder_input=(224, 224), c2_input=(88, 72),
                 c2_heatmap=(88, 72), c2_overlay=(88, 72))
    for name, size in sizes.items():
        url = details["images"][name]
        assert url.startswith("data:image/png;base64,")
        with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as preview:
            assert (preview.format, preview.size) == ("PNG", size)
            preview.verify()

    for name, size in [("CLIP", 768), ("DINO", 768)]:
        embedding = details["encoders"][name]
        assert embedding["dimensions"] == size
        assert len(embedding["preview"]) == 32
        assert np.isfinite(embedding["preview"]).all()
        assert np.isfinite(embedding["norm"]) and embedding["norm"] > 0
    assert details["timings"]["total"] > 0
