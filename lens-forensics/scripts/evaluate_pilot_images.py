"""Frozen transfer checks on unpaired candidates; never infer cross-source accuracy."""
import io
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch

from app.demo import analyze, models
from scripts.prepare_small_edit_pilot import plate_images


def main():
    torch.set_num_threads(4)
    root = Path('data/pilot')
    out = Path('outputs/pilot_images')
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((root / 'inventory.json').read_text())['rows']
    plates = dict(enumerate(plate_images((root / 'plates.part').read_bytes())))
    faces = pq.read_table(root / 'face_train.parquet')
    scores = out / 'predictions.jsonl'
    done = {r['pixel_sha256'] for r in map(json.loads, scores.read_text().splitlines())} if scores.exists() else set()
    print('Device', models()[0], 'cached', len(done), flush=True)
    started = time.monotonic()
    for i, row in enumerate(rows):
        if row['pixel_sha256'] in done:
            continue
        raw = plates[row['index']][1] if row['domain'] == 'plate' else faces['image'][row['index']].as_py()
        result = analyze(raw)
        boxes = row.get('face_boxes_xywh', [])
        if row['domain'] == 'plate':
            points = np.array(row['plate_corners'])
            x, y = points.min(axis=0)
            w, h = points.max(axis=0) - [x, y]
            boxes = [[x, y, w, h]]
        crop = None
        if boxes:
            x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
            with Image.open(io.BytesIO(raw)) as image:
                bounds = (max(0, int(x-.25*w)), max(0, int(y-.25*h)),
                          min(image.width, int(x+1.25*w)), min(image.height, int(y+1.25*h)))
                buffer = io.BytesIO()
                image.crop(bounds).convert('RGB').save(buffer, format='PNG')
                crop = analyze(buffer.getvalue())
        record = dict(**row, full=result, crop=crop,
                      crop_source='annotation_diagnostic' if row['domain'] == 'plate' else 'automatic_yunet')
        with scores.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record) + '\n')
        if (i+1) % 25 == 0:
            print(i+1, 'of', len(rows), 'seconds', round(time.monotonic()-started), flush=True)
    results = [json.loads(s) for s in scores.read_text().splitlines()]
    assert len(results) == len(rows) and len({r['pixel_sha256'] for r in results}) == len(rows)
    summary = {}
    for domain in ('plate', 'face'):
        group = [r for r in results if r['domain'] == domain]
        summary[domain] = dict(n=len(group))
        for view in ('full', 'crop'):
            use = [r[view] for r in group if r[view] is not None]
            summary[domain][view] = dict(n=len(use), flagged=sum(r['flagged'] for r in use),
                                        median_score=float(np.median([r['score'] for r in use])))
    summary['limitations'] = ['Unverified authenticity and manipulation labels.',
        'No accuracy or AUROC across different-domain candidates.',
        'Crop thresholds are inherited from full-image calibration and are unvalidated.',
        'Plate crops use annotations and are diagnostic only.',
        'PNG crop export changes encoding relative to full images.',
        'Object size does not measure edited area.']
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
