"""Local image demo comparing the trained LENS fusion and MaskCLIP."""

import base64
import hashlib
import io
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import SimpleNamespace

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps
from transformers import AutoModel, CLIPVisionModelWithProjection

from lens import load_rgb_image, prepare_image_no_resample
from lens.stage0_covariates import extract_stage0_covariates
from lens.stage1_c2_frequency import extract_c2_frequency
from lens.stage2_patch_scorer import PatchScorer
from lens.stage3_pooling import make_pooler
from scripts.extract_gpu5000 import prepare

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI()
lock = Lock()


class ComparisonUnavailable(RuntimeError):
    """An inference or calibration dependency is unavailable."""


@lru_cache(maxsize=1)
def models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = CLIPVisionModelWithProjection.from_pretrained(ROOT / "data/weights/clip", local_files_only=True)
    dino = AutoModel.from_pretrained("facebook/dinov2-base", local_files_only=True,
                                    revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415")
    for encoder in (clip, dino):
        encoder.eval().to(device)
        if device == "cuda":
            encoder.half()
    artifacts = joblib.load(ROOT / "outputs/gpu5000/models.joblib")
    scorer = PatchScorer.load(ROOT / "outputs/expanded/c2.pkl")
    pooling = json.loads((ROOT / "outputs/expanded/metrics.json").read_text())["pooling"]
    pooler = make_pooler(method=pooling["method"], alpha=pooling["topk_alpha"],
                         blur_ksize=pooling["blur_ksize"], mean_weight=pooling["mean_weight"])
    return device, clip, dino, artifacts, scorer, pooler


def png_preview(image):
    image.thumbnail((512, 512))
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@lru_cache(maxsize=1)
def comparison_calibration():
    return json.loads((ROOT / "outputs/presentation_comparison/metrics.json").read_text())


@lru_cache(maxsize=1)
def maskclip_model():
    if not torch.cuda.is_available():
        raise ComparisonUnavailable("MaskCLIP requires an available CUDA GPU.")
    from scripts.evaluate_maskclip import CHECKPOINT, SOURCE, load_model

    if not CHECKPOINT.is_file() or not (SOURCE / "model/MaskCLIP.py").is_file():
        raise ComparisonUnavailable("The local MaskCLIP checkpoint or OpenSDI source is missing.")
    return load_model()


@torch.inference_mode()
def analyze(data, explain=False):
    started = previous = perf_counter()
    timings = {}

    def mark(stage):
        nonlocal previous
        now = perf_counter()
        timings[stage] = (now - previous) * 1000
        previous = now

    with Image.open(io.BytesIO(data)) as image:
        rgb = load_rgb_image(image)
        if explain:
            input_info = dict(width=rgb.shape[1], height=rgb.shape[0], format=image.format,
                              sha256=hashlib.sha256(data).hexdigest(), exif_present=bool(image.getexif()))
    mark("decode")
    # Share the exact full-frame preprocessing used for feature extraction.
    canvas = prepare(SimpleNamespace(image_path=io.BytesIO(data)))
    mark("encoder_preparation")
    device, clip, dino, artifacts, scorer, pooler = models()
    mark("model_loading")
    patch_size = 8
    with threadpool_limits(limits=1, user_api="blas"):
        quality = extract_stage0_covariates(rgb)
        c2 = extract_c2_frequency(rgb, patch_size=patch_size, jpeg_qf=quality.jpeg_qf)
    patch_map = scorer.predict_patch_map(c2["features"], c2["grid_shape"])
    scores = {"C2": float(pooler.pool(patch_map))}
    mark("c2")
    encoders = {}
    x = torch.from_numpy(canvas.copy()).to(device).float() / 255
    for name, encoder, mean, std in (
        ("CLIP", clip, (.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)),
        ("DINO", dino, (.485, .456, .406), (.229, .224, .225)),
    ):
        tensor = ((x - torch.tensor(mean, device=device)) / torch.tensor(std, device=device)).permute(2, 0, 1)[None]
        result = encoder(pixel_values=tensor.half() if device == "cuda" else tensor)
        vector = result.image_embeds if name == "CLIP" else result.last_hidden_state[:, 0]
        vector = vector.float().cpu().numpy().astype(float)
        scores[name] = float(artifacts[name].predict_proba(vector)[0, 1])
        if explain:
            encoders[name] = dict(dimensions=vector.shape[1], preview=vector[0, :32].tolist(),
                                  norm=float(np.linalg.norm(vector)))
        mark(name)
    score = sum(artifacts["weights"][name] * value for name, value in scores.items())
    threshold = artifacts["thresholds"]["fusion"]["youden"]
    response = dict(score=score, threshold=threshold, flagged=bool(score >= threshold),
                    components=scores, device="RTX 4070 GPU" if device == "cuda" else "CPU")
    mark("fusion")
    if explain:
        # Match the native-resolution padding used inside extract_c2_frequency.
        c2_rgb, _ = prepare_image_no_resample(rgb, target_size=None, patch_size=patch_size)
        c2_preview = Image.fromarray(c2_rgb)
        c2_input = png_preview(c2_preview)
        patch_levels = np.rint(np.clip(patch_map, 0, 1) * 255).astype(np.uint8)
        heatmap = ImageOps.colorize(Image.fromarray(patch_levels), "#211645", "#ffcc64")
        heatmap = heatmap.resize(c2_preview.size, Image.Resampling.NEAREST)
        overlay = Image.blend(c2_preview, heatmap, 0.45)
        features = c2["features"]
        response["explain"] = dict(
            input=input_info,
            images=dict(input=png_preview(Image.fromarray(rgb)), encoder_input=png_preview(Image.fromarray(canvas)),
                        c2_input=c2_input, c2_heatmap=png_preview(heatmap), c2_overlay=png_preview(overlay)),
            c2=dict(grid_shape=list(c2["grid_shape"]), feature_count=features.shape[1],
                    patch_count=features.shape[0], feature_names=c2["feature_names"],
                    feature_means=features.mean(axis=0, dtype=np.float64).tolist(),
                    patch_size=patch_size, prepared_width=c2_rgb.shape[1], prepared_height=c2_rgb.shape[0],
                    jpeg_qf=float(quality.jpeg_qf)),
            encoders=encoders,
            weights={name: float(artifacts["weights"][name]) for name in scores},
            timings=timings,
            note="Diagnostic C2 patch scores on the patch-aligned image. This map has not been validated for segmentation.",
        )
        mark("previews")
        timings["total"] = (previous - started) * 1000
    return response


def compare(data):
    try:
        calibration = comparison_calibration()
        thresholds = calibration["thresholds"]
        lens_threshold = thresholds["LENS"]
        mask_threshold = thresholds["MaskCLIP"]
        calibration_n = calibration["calibration"]["n"]
    except (OSError, ValueError, KeyError) as exc:
        raise ComparisonUnavailable("The shared comparison calibration could not be loaded.") from exc
    lens = analyze(data, explain=True)
    lens.update(threshold=lens_threshold, flagged=lens["score"] >= lens_threshold)
    try:
        model_start = perf_counter()
        model = maskclip_model()
        from scripts.evaluate_maskclip import explain_prediction, prepare_with_preview
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, ComparisonUnavailable):
            raise
        raise ComparisonUnavailable("The local MaskCLIP model could not be loaded.") from exc
    decode_start = perf_counter()
    image, resized = prepare_with_preview(data)
    inference_start = perf_counter()
    details = explain_prediction(model, image)
    preview_start = perf_counter()
    score = details.pop("score")
    if not np.isfinite(score):
        raise ComparisonUnavailable("MaskCLIP returned a nonfinite score.")
    prepared = Image.fromarray(resized)
    levels = np.rint(np.clip(details.pop("mask"), 0, 1) * 255).astype(np.uint8)
    heatmap = ImageOps.colorize(Image.fromarray(levels), "#211645", "#ffcc64")
    details.update(
        input=dict(lens["explain"]["input"]),
        images=dict(resized_input=png_preview(prepared.copy()),
                    encoder_input=png_preview(Image.fromarray(details.pop("encoder_rgb"))),
                    mask_heatmap=png_preview(heatmap.copy()),
                    mask_overlay=png_preview(Image.blend(prepared, heatmap, 0.45))),
        note="Diagnostic MaskCLIP mask on the stretched 512 × 512 input. "
             "Localization has not been validated for this comparison.",
    )
    finished = perf_counter()
    details["timings"] = dict(
        model_loading=(decode_start - model_start) * 1000,
        decode_and_resize=(inference_start - decode_start) * 1000,
        inference=(preview_start - inference_start) * 1000,
        previews=(finished - preview_start) * 1000,
        total=(finished - model_start) * 1000,
    )
    maskclip = dict(score=score, threshold=mask_threshold, flagged=score >= mask_threshold,
                    device=torch.cuda.get_device_name(), explain=details)
    policy = dict(description="Separate score thresholds fitted on the same clean public-test-origin calibration images.",
                  calibration_n=calibration_n, target_fpr=0.05)
    return dict(LENS=lens, MaskCLIP=maskclip, policy=policy)


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).with_name("demo.html")).read_text(encoding="utf-8")


@app.post("/analyze")
async def run(file: UploadFile = File(...)):
    data = await file.read(20 * 1024 * 1024 + 1)
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(413, "Choose an image smaller than 20 MB.")
    try:
        # Keep GPU use bounded when several visitors submit together.
        import starlette.concurrency

        def work():
            with lock:
                return compare(data)
        return await starlette.concurrency.run_in_threadpool(work)
    except ComparisonUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "The image could not be read. Try PNG or JPEG.")
