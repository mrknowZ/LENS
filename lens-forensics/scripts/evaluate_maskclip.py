"""Official MaskCLIP weights on the fixed LENS split and paired degradations."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import subprocess
import time
import types

import clip
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from scripts.evaluate_robustness import CONDITIONS, transform, record_path
from scripts.train_pilot_score_fusion import threshold_at_5pct
from scripts.train_gpu_fusion import classification_metrics

UPSTREAM = '02c93d4891303637cb5d6852d3de63a099d69843'
REVISION = '765f09adbce63ae201dfa451256fbbc419919450'
ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'data/weights/maskclip/MaskCLIP_sd15_20241108_09_14_22.pth'
SOURCE = ROOT / 'baselines/OpenSDI'
OUT = Path('outputs/maskclip')
MEAN = (.48145466, .4578275, .40821073)
STD = (.26862954, .26130258, .27577711)


class SkipInitialization(ast.NodeTransformer):
    """Final strict checkpoint loading supersedes MAE initialization weights."""
    def visit_Expr(self, node):
        if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and ast.unparse(node.value.func) == 'self.vit_model.load_state_dict'):
            self.removed += 1
            return None
        return self.generic_visit(node)


def load_model():
    actual_commit = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_commit != UPSTREAM:
        raise ValueError('Unexpected upstream revision')
    provenance = json.loads(CHECKPOINT.with_name('provenance.json').read_text())
    if provenance['revision'] != REVISION or CHECKPOINT.stat().st_size != provenance['bytes']:
        raise ValueError('Checkpoint provenance mismatch')
    # mmap avoids copying the complete checkpoint into RAM before construction.
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False, mmap=True)
    state = checkpoint['model']
    if any(k.startswith('module.') for k in state):
        state = {k.removeprefix('module.'): v for k, v in state.items()}
    clip_state = {k.removeprefix('clip.'): v for k, v in state.items() if k.startswith('clip.')}
    if not clip_state:
        raise ValueError('Checkpoint has no full CLIP encoder')
    encoder = clip.model.build_model(clip_state).float()
    sys.path.insert(0, str(SOURCE))
    # Import the upstream architecture without its training registry dependency.
    package = types.ModuleType('model')
    package.__path__ = [str(SOURCE / 'model')]
    sys.modules['model'] = package
    path = SOURCE / 'model/clip_utils.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    rewrite = SkipInitialization()
    rewrite.removed = 0
    tree = ast.fix_missing_locations(rewrite.visit(tree))
    assert rewrite.removed == 1
    module = types.ModuleType('model.clip_utils')
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    path = SOURCE / 'model/MaskCLIP.py'
    source = path.read_text(encoding='utf-8')
    for old, new in [('from IMDLBenCo.registry import MODELS', ''),
                     ('@MODELS.register_module()', ''),
                     ('"pred_label": pred_label,', '''"pred_label": pred_label,
                        "image_score": probs.softmax(dim=1)[:, 1],
                        "encoder_input": clip_image,
                        "selected_cls": selected_features[0],
                        "embedding": cls_features,
                        "text_embeddings": text_features_mean,
                        "logits": probs,''')]:
        assert source.count(old) == 1
        source = source.replace(old, new)
    module = types.ModuleType('model.MaskCLIP')
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), 'exec'), module.__dict__)
    original = clip.load
    try:
        clip.load = lambda *_args, **_kwargs: (encoder, None)
        model = module.MaskCLIP('ViTL')
    finally:
        clip.load = original
    # A partial load would invalidate the comparison.
    model.load_state_dict(state, strict=True)
    del checkpoint, state, clip_state
    return model.eval().cuda()


def prepare_with_preview(raw):
    with Image.open(io.BytesIO(raw)) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
    # Matches official albumentations Resize/Normalize, including linear interpolation.
    resized = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
    image = (resized.astype(np.float32) / 255 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(image).permute(2, 0, 1)[None].cuda(), resized


def prepare(raw):
    return prepare_with_preview(raw)[0]


def full_forward(model, image):
    mask = torch.zeros((1, 1, 512, 512), device=image.device)
    return model(image, mask, torch.zeros(1, dtype=torch.long, device=image.device), mask)


@torch.inference_mode()
def predict(model, raw):
    output = full_forward(model, prepare(raw))
    score = float(output['image_score'].item())
    hard = int(output['pred_label'].item())
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid MaskCLIP score')
    assert hard == int(score > .5) or abs(score-.5) < 1e-6
    return score, hard


@torch.inference_mode()
def explain_prediction(model, image):
    output = full_forward(model, image)
    logits = output['logits'][0]
    probabilities = logits.softmax(dim=0)
    cls = output['selected_cls'][0]
    embedding = output['embedding'][0]
    text_norms = output['text_embeddings'].norm(dim=-1)
    encoder_rgb = output['encoder_input'][0].permute(1, 2, 0).cpu().numpy()
    encoder_rgb = np.rint((encoder_rgb * np.array(STD) + np.array(MEAN)) * 255).clip(0, 255).astype(np.uint8)
    return dict(
        score=float(output['image_score'].item()),
        encoder_rgb=encoder_rgb,
        mask=output['pred_mask'][0, 0].cpu().numpy(),
        cls=dict(layers=list(model.selected_layers), dimensions=cls.shape[-1],
                 preview=cls[:, :8].tolist(), norms=cls.norm(dim=-1).tolist()),
        embedding=dict(dimensions=embedding.numel(), preview=embedding[:32].tolist(), norm=float(embedding.norm())),
        classes={name: dict(logit=float(logits[i]), probability=float(probabilities[i]),
                            text_embedding_norm=float(text_norms[i]))
                 for i, name in enumerate(('real', 'fake'))},
    )


@torch.inference_mode()
def predict_classification(model, raw):
    # The original image classification head does not depend on the mask decoder.
    image = prepare(raw)
    small = torch.nn.functional.interpolate(image, size=(224, 224), mode='bilinear', align_corners=True)
    model.clip.encode_image(small)
    features = torch.stack([h.output for h in model.hooks], dim=2)
    cls = features[0, :, model.selected_layers, :]
    prompts, tokens = model.prompt_learner(model.clip, ['an image']*2, image.device)
    text = model.encode_text(prompts, tokens)
    chunks = torch.chunk(text, 2, dim=0)
    text = torch.stack([c.mean(0) for c in chunks])
    text = text / text.norm(dim=-1, keepdim=True)
    logits = model.cls_aggregator(cls) @ text.t()
    score = float(logits.softmax(dim=1)[0, 1].item())
    hard = int(logits.argmax(dim=1).item())
    if not np.isfinite(score):
        raise ValueError('Nonfinite classification score')
    return score, hard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    print('Strict load passed; CUDA memory MB', torch.cuda.memory_allocated()/1e6, flush=True)
    manifest = json.loads(Path('data/expanded/manifest.json').read_text())
    rows = [r for r in manifest if r['split'] in ('cal', 'test')]
    jobs = [(c, r) for c in CONDITIONS for r in rows
            if r['split']=='test' or (c=='clean' and 'shard' not in r)]
    path = OUT / 'predictions.jsonl'
    cached = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    done = {(r['condition'], r['id']) for r in cached}
    start = time.monotonic()
    raw = record_path(rows[0]).read_bytes()
    full = predict(model, raw)
    fast = predict_classification(model, raw)
    assert abs(full[0]-fast[0]) < 1e-6 and full[1] == fast[1], (full, fast)
    print('Full forward and classification-only path agree', full, flush=True)
    for i, (condition, row) in enumerate(jobs):
        if (condition, row['sample_id']) in done:
            continue
        raw = transform(record_path(row).read_bytes(), condition)
        score, hard = predict_classification(model, raw)
        result = dict(id=row['sample_id'], source_id=row['source_image_id'], split=row['split'],
                      label=row['label'], area=row['mask_area_ratio'], public_test_origin='shard' not in row,
                      condition=condition, score=score, hard_label=hard)
        with path.open('a') as f:
            f.write(json.dumps(result)+'\n')
        if (i+1) % 25 == 0 or args.smoke:
            print(i+1, '/', len(jobs), 'elapsed', round(time.monotonic()-start), flush=True)
        if args.smoke:
            return
    data = [json.loads(l) for l in path.read_text().splitlines()]
    assert len(data) == len(jobs) and len({(r['condition'],r['id']) for r in data}) == len(jobs)
    # Restrict calibration to official-test-origin sources, outside checkpoint training.
    cal = [r for r in data if r['split'] == 'cal' and r['condition'] == 'clean' and r['public_test_origin']]
    threshold = threshold_at_5pct(np.array([r['label'] for r in cal]), np.array([r['score'] for r in cal]))
    import timm
    report = dict(upstream_commit=UPSTREAM, checkpoint_revision=REVISION,
                  versions=dict(torch=torch.__version__, timm=timm.__version__,
                                openai_clip_commit='d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'),
                  checkpoint=CHECKPOINT.name, threshold=threshold, calibration_n=len(cal),
                  score='softmax fake probability from original classification logits; original hard predictions also saved',
                  precision='float32', preprocessing='official 512x512 linear resize and CLIP normalization',
                  caveat='591/750 local test images originate in checkpoint training dataset; all-test comparison is contaminated.',
                  adaptations=['training registry omitted', 'redundant pretrained initialization skipped before strict load',
                               'continuous classification score exposed without changing logits', 'dummy targets affect losses only',
                               'classification-only forward matches full forward; decoder omitted during image scoring'],
                  conditions={})
    for condition in CONDITIONS:
        group = [r for r in data if r['split']=='test' and r['condition']==condition]
        report['conditions'][condition] = {}
        for name, use in [('all_test', group), ('public_test_origin', [r for r in group if r['public_test_origin']])]:
            report['conditions'][condition][name] = {}
            for subset, selected in [('all', use), ('small', [r for r in use if r['label']==0 or 0<r['area']<=.05])]:
                y, s = np.array([r['label'] for r in selected]), np.array([r['score'] for r in selected])
                report['conditions'][condition][name][subset] = dict(n=len(y), auc=float(roc_auc_score(y,s)),
                    ap=float(average_precision_score(y,s)), **classification_metrics(y, s>=threshold))
    # Checkpoint hash is computed once after inference for the reproducibility record.
    digest = hashlib.file_digest(CHECKPOINT.open('rb'), 'sha256').hexdigest()
    report['checkpoint_sha256'] = digest
    (OUT / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print('Completed MaskCLIP evaluation', flush=True)


if __name__ == '__main__':
    main()
