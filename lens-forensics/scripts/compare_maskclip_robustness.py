"""Paired comparison using clean independent-origin calibration and locked cutoffs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from scripts.evaluate_fixed_split import bootstrap_auc
from scripts.train_pilot_score_fusion import threshold_at_5pct
from scripts.train_gpu_fusion import classification_metrics


def main():
    out = Path('outputs/presentation_comparison')
    out.mkdir(parents=True, exist_ok=True)
    report_dir = Path('docs/research')
    manifest = json.loads(Path('data/expanded/manifest.json').read_text())
    rows = {r['sample_id']: r for r in manifest}
    mask = [json.loads(s) for s in Path('outputs/maskclip/predictions.jsonl').read_text().splitlines()]
    mask_rows = {(r['condition'],r['id']): r for r in mask}
    assert len(mask_rows) == len(mask)
    names = ['C2', 'LENS', 'MaskCLIP']
    with np.load('outputs/gpu5000/scores.npz') as original:
        ids = original['ids'].astype(str)
        cal = (original['splits']=='cal') & np.array(['shard' not in rows[i] for i in ids])
        cal_ids, cal_labels = ids[cal], original['labels'][cal]
        cal_scores = np.column_stack([original['C2'][cal], original['fusion'][cal],
            [mask_rows['clean',i]['score'] for i in cal_ids]])
    thresholds = np.array([threshold_at_5pct(cal_labels,s) for s in cal_scores.T])
    with np.load('outputs/robustness/scores.npz') as data:
        ids, labels, areas = data['ids'].astype(str), data['labels'], data['areas']
        origin = data['public_test_origin']
        conditions = data['conditions'].astype(str).tolist()
        matrices = []
        for index, condition in enumerate(conditions):
            m = [mask_rows[condition,i] for i in ids]
            np.testing.assert_array_equal([r['label'] for r in m], labels)
            np.testing.assert_array_equal([r['area'] for r in m], areas)
            matrices.append(np.column_stack([data['C2'][index],data['fusion'][index],[r['score'] for r in m]]))
    scores = np.stack(matrices)
    assert len(set(int(rows[i]['source_image_id']) for i in ids)) == len(ids)
    report = dict(methods=names, conditions=conditions, thresholds=dict(zip(names, thresholds.tolist())),
        calibration=dict(n=len(cal_ids), negatives=int((cal_labels==0).sum()),
                         false_positives={n:int(((s>=t)&(cal_labels==0)).sum()) for n,s,t in zip(names,cal_scores.T,thresholds)}),
        status='Exploratory analysis; independent-origin test samples were previously inspected during LENS development.',
        training_exposure='All-test includes 591 samples originating in the official MaskCLIP training dataset. Primary comparison restricts to 159 public-test-origin samples.',
        uncertainty='5000 paired stratified bootstrap resamples; test sources unique. Conditional on fitted models and clean calibration thresholds.',
        subsets={})
    for subset, use in [('primary159',origin),('supplementary750',np.ones(len(ids),bool))]:
        report['subsets'][subset] = {}
        for group, selected in [('all',use),('small',use & ((labels==0)|((areas>0)&(areas<=.05))))]:
            y = labels[selected]
            values = scores[:,selected,:].transpose(1,0,2).reshape(len(y),-1)
            auc_draws = bootstrap_auc(values, y)
            pred = values >= np.tile(thresholds, len(conditions))
            rng = np.random.default_rng(42)
            recall = rng.multinomial((y==1).sum(), np.ones((y==1).sum())/(y==1).sum(), size=5000) @ pred[y==1] / (y==1).sum()
            fpr = rng.multinomial((y==0).sum(), np.ones((y==0).sum())/(y==0).sum(), size=5000) @ pred[y==0] / (y==0).sum()
            group_report = {}
            for ci, condition in enumerate(conditions):
                group_report[condition] = {}
                for mi, name in enumerate(names):
                    index=ci*len(names)+mi
                    s=values[:,index]
                    result=dict(n=len(y), auc=float(roc_auc_score(y,s)), ap=float(average_precision_score(y,s)),
                                **classification_metrics(y,pred[:,index]))
                    for metric, draws in [('auc',auc_draws),('tpr',recall),('fpr',fpr)]:
                        result[metric+'_ci95']=np.quantile(draws[:,index],[.025,.975]).tolist()
                        if name=='MaskCLIP':
                            result[metric+'_delta_vs_LENS_ci95']=np.quantile(draws[:,index]-draws[:,ci*3+1],[.025,.975]).tolist()
                    group_report[condition][name]=result
            report['subsets'][subset][group]=group_report
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    fig, axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    display=['Clean','JPEG 90','JPEG 70','JPEG 50','Resize 50%','Resize 25%']
    colors=['#7b8794','#277da1','#e89b36']
    primary=report['subsets']['primary159']
    for ax,metric,title,group in zip(axes,['auc','tpr','fpr'],['Overall AUROC','Small-edit recall','False-positive rate'],['all','small','all']):
        for name,color in zip(names,colors):
            v=[primary[group][c][name][metric] for c in conditions]
            ax.plot(display,v,'o-',label=name,color=color)
        ax.set_title(title)
        ax.set_ylim(0,1)
        ax.tick_params(axis='x',labelrotation=45)
        ax.grid(alpha=.2)
        if metric != 'auc':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend()
    fig.suptitle('159 official-test-origin images · thresholds fixed on clean validation')
    for ext in ['png','pdf']:
        fig.savefig(report_dir/('maskclip-robustness.'+ext),dpi=200)
    def table(subset,condition):
        lines=['| Model | Overall AUROC | Small-edit AUROC | Small-edit recall | False alarms |', '|---|---:|---:|---:|---:|']
        for name in names:
            a=report['subsets'][subset]['all'][condition][name]
            s=report['subsets'][subset]['small'][condition][name]
            lines.append(f"| {name} | {a['auc']:.3f} | {s['auc']:.3f} | {s['tp']}/{s['tp']+s['fn']} ({100*s['tpr']:.1f}%) | {a['fp']}/{a['fp']+a['tn']} ({100*a['fpr']:.1f}%) |")
        return '\n'.join(lines)
    lines=['# MaskCLIP and robustness comparison','',
        'The released MaskCLIP classifier outperformed the current LENS fusion on the primary subset. Its clean-image AUROC was 0.980 versus 0.896, and it detected 22/28 small edits versus 4/28. These findings support using MaskCLIP as the stronger baseline for further work.', '',
        'Resizing strongly destabilized LENS thresholds. MaskCLIP maintained stronger ranking and lower false alarms under resizing. JPEG quality 90 increased MaskCLIP false alarms to 13/48 (27.1%), despite its high AUROC. Neither model can be described as uniformly reliable under all tested transformations.', '',
        '## Protocol','',
        'Use official OpenSDI MaskCLIP checkpoint '+Path('outputs/maskclip/metrics.json').read_text().split('"checkpoint": ')[1].split(',')[0]+'.',
        'All models use thresholds targeting at most 5% false positives on the same 161 clean validation images originating in the official test dataset. Thresholds remain fixed under degradation. The 159 test sources are disjoint from local training and calibration sources. This is an exploratory follow-up on a previously inspected test set.', '',
        'The released MaskCLIP model was trained on the official OpenSDI training set. Of our 750 local test images, 591 came from that training set. Their inclusion gives potentially optimistic MaskCLIP performance. The main comparison therefore uses the 159 official-test-origin images. The 750-image table is supplementary and cannot establish an unseen-data advantage.', '',
        'MaskCLIP is evaluated using the original image classification head, with a continuous score taken from its logits. The faster classification-only path was checked against a full forward pass. Checkpoint keys loaded strictly. Source revisions, checksum and adapter details are recorded in outputs/maskclip/metrics.json. No MaskCLIP retraining or checkpoint selection on our test scores was performed.', '',
        'Training budgets differ. MaskCLIP uses the released authors-trained checkpoint; LENS classifiers use the local 3,500-image training split. This experiment compares the available systems. It does not isolate an architecture advantage under matched training data.', '',
        '## Primary clean comparison','',table('primary159','clean'),'',
        '## Degradation comparisons on the same 159 images','',
        '| Condition | Model | AUROC | Small-edit recall | False-positive rate |','|---|---|---:|---:|---:|']
    for c in conditions:
        for n in names:
            a=primary['all'][c][n];s=primary['small'][c][n]
            lines.append(f"| {c} | {n} | {a['auc']:.3f} | {100*s['tpr']:.1f}% | {100*a['fpr']:.1f}% |")
    lines += ['', 'JPEG qualities 90, 70 and 50 use PIL JPEG export with chroma subsampling 2. Resizing uses bicubic interpolation to 50% or 25% of each original dimension, saved losslessly as PNG. The same transformed pixels are supplied to each detector before its own preprocessing. No test-time augmentation or retraining was used.', '',
        '## Clean-image uncertainty on the primary subset','',
        '| Model | Overall AUROC 95% interval | Small-edit recall 95% interval |',
        '|---|---:|---:|']
    for name in names:
        a=primary['all']['clean'][name]['auc_ci95']
        s=primary['small']['clean'][name]['tpr_ci95']
        lines.append(f'| {name} | {a[0]:.3f}–{a[1]:.3f} | {100*s[0]:.1f}–{100*s[1]:.1f}% |')
    delta=primary['all']['clean']['MaskCLIP']['auc_delta_vs_LENS_ci95']
    lines += ['',f'The paired 95% interval for MaskCLIP minus LENS overall AUROC is [{delta[0]:.3f}, {delta[1]:.3f}]. Intervals condition on the fitted models and validation thresholds and use 5,000 paired stratified resamples. Test source IDs are unique. They do not include training or threshold-selection uncertainty.', '',
        '![Paired robustness comparison](maskclip-robustness.png)','',
        '## Supplementary clean comparison on all 750 images','',table('supplementary750','clean'),'',
        '## Presentation boundaries','',
        'All examples are from the existing public SD1.5 dataset subset. Small edit area refers to the stored original mask ratio, not a newly verified post-resize mask. Below-1% edits, face-specific accuracy, plate-specific accuracy and pixel localization are not tested here. The primary subset is small, so report its counts and bootstrap intervals. AUROC and recall cannot be directly substituted for the pixel IoU/F1 on the OpenSDI leaderboard.', '',
        'See outputs/presentation_comparison/metrics.json for paired 95% intervals and outputs/robustness/metrics.json for the full LENS robustness experiment using its original clean calibration policy. Do not combine numbers from different calibration policies into one operating-point comparison.', '']
    (report_dir/'maskclip-robustness-findings.md').write_text('\n'.join(lines),encoding='utf-8')
    print(table('primary159','clean'))
    print('Saved paired comparison, report and figures')


if __name__=='__main__':
    main()
