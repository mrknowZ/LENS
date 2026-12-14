"""Generate the pilot findings and publication-style comparison figure."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    metrics = json.loads(Path('outputs/pilot5000/metrics.json').read_text())
    transfer = json.loads(Path('outputs/pilot_images/summary.json').read_text())
    folder = Path('docs/research')
    names = ['C2', 'frozen_fusion', 'pilot_fusion']
    labels = ['C2', 'Existing fusion', 'Retrained fusion']
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout='constrained')
    for ax, key, title in zip(axes, ['tpr', 'fpr'], ['Small-edit recall', 'False positive rate']):
        values = [metrics['methods'][n]['test_at_most_5pct'][key]*100 for n in names]
        ax.bar(labels, values, color=['#7b8794', '#277da1', '#e89b36'])
        ax.set_title(title)
        ax.set_ylabel('Percent')
        ax.set_ylim(0, max(values)*1.25)
        ax.tick_params(axis='x', labelrotation=15)
        for x, y in enumerate(values):
            ax.text(x, y+.3, f'{y:.1f}', ha='center')
    fig.suptitle('Held-out results at a 5% validation false-positive target')
    for ext in ('png', 'pdf'):
        fig.savefig(folder / ('pilot-comparison.'+ext), dpi=200)
    rows = []
    for name, label in zip(names, labels):
        m = metrics['methods'][name]
        a, s = m['all_test'], m['test_at_most_5pct']
        rows.append(f"| {label} | {a['auc']:.4f} | {s['auc']:.4f} | {s['tp']}/144 ({100*s['tpr']:.1f}%) | {a['fp']}/292 ({100*a['fpr']:.1f}%) |")
    text = '\n'.join([
        '# Findings from the small-edit pilot', '', '13 December 2026', '',
        'The existing fusion remains the stronger detector. Score-fusion retraining did not improve small-edit recall.', '',
        '## Training and validation', '',
        'Fit a standardized logistic regression on the existing three scores using 3,500 training images. '
        'Selected C from 0.01, 0.1, 1 and 10 using 750 validation images. '
        'C = 10 won among the retrained candidates. Foundation encoders and C2 stayed frozen. '
        'Classifier training ran on CPU. New-sample CLIP and DINOv2 inference ran on the RTX 4070.', '',
        'There were 4,998 source groups and no source overlap across partitions. '
        'Each model threshold allowed at most 15 false positives among 306 validation negatives (4.90%). '
        'The 750-image test contained 292 negatives and 458 positives, including 144 edits covering at most 5%.', '',
        '| Model | Overall AUROC | Small-edit AUROC | Small-edit recall | Test false positives |',
        '|---|---:|---:|---:|---:|', *rows, '',
        'The retrained model lost 4.86 percentage points of small-edit recall versus the existing fusion '
        '(paired 95% source-bootstrap interval -9.02 to -1.30 points). Its false-positive rate fell '
        '0.68 points (interval -1.75 to 0 points). AUROC differences were inconclusive. '
        'These intervals condition on fitted models and chosen thresholds.', '',
        'This is an exploratory follow-up on a previously inspected test set. '
        'Thresholds were selected on validation. The stricter operating point explains why recall is '
        'lower than earlier Youden-threshold reports. Results from different thresholds cannot be compared as the same operating point.', '',
        '![Model comparison](pilot-comparison.png)', '',
        '## New image transfer check', '',
        '| Candidate domain | Whole-image flags | Crop flags |',
        '|---|---:|---:|',
        f"| Vehicle photographs | {transfer['plate']['full']['flagged']}/250 | {transfer['plate']['crop']['flagged']}/250 |",
        f"| Face-swap candidates | {transfer['face']['full']['flagged']}/250 | {transfer['face']['crop']['flagged']}/247 |", '',
        'This check used the existing fusion and its original Youden threshold, unlike the 5% target above. '
        'The candidate labels have not been independently verified. These counts measure flags, not accuracy. '
        'Vehicle and face images come from different datasets, so treating them as two classes would confound domain with authenticity.', '',
        'Face crops used automatic YuNet detections. Plate crops used annotation polygons and are an oracle diagnostic. '
        'Crops include 25% context on each side and inherit an unvalidated whole-image threshold. '
        'They were exported as PNG, which also changes encoding. The increased vehicle flag count '
        'shows that simple cropping needs separate calibration and matched negative controls. '
        'No edited-area masks or paired plate manipulations are available. Plate area is not edit area.', '',
        '## Decision and remaining work', '',
        'Keep the existing fusion for the demo. Use full-frame genuine and edited images from the same sources '
        'to train local evidence. Add verified masks and below-1% edits before assessing localization or claiming '
        'plate-edit detection. The 500 candidates were scored but excluded from classifier training. '
        'Published results on other datasets are not directly comparable to these numbers.', '',
        'Reproduce from lens-forensics with the project environment using '
        '`python -m scripts.evaluate_pilot_images`, `python -m scripts.train_pilot_score_fusion` '
        'and `python -m scripts.report_small_edit_pilot`. Predictions are checkpointed in '
        '`outputs/pilot_images/predictions.jsonl`. The new model and metrics are in `outputs/pilot5000`.', ''])
    (folder / 'small-edit-pilot-findings.md').write_text(text, encoding='utf-8')
    print('Saved findings, PNG and PDF in', folder)


if __name__ == '__main__':
    main()
