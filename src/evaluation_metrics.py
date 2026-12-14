"""Evaluate frozen validation probabilities without retraining or test access."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score, precision_recall_curve, auc

import reproducibility_core as core


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
SEEDS = [20261011, 20261012, 20261013, 20261014, 20261015]
ARMS = ['unet_common_loss', 'sr_lambda_0.05']
OUT = ROOT / 'analysis'
EIGHT = np.ones((3, 3), dtype=np.uint8)


def boundary_scores(pred, truth):
    if not truth.any():
        return None
    if not pred.any():
        return {'boundary_iou': 0.0, 'boundary_f1': 0.0, 'contour_distance': None, 'complete_miss': True}
    pb = pred & (ndi.distance_transform_edt(pred) <= 2)
    tb = truth & (ndi.distance_transform_edt(truth) <= 2)
    union = np.count_nonzero(pb | tb)
    biou = np.count_nonzero(pb & tb) / union if union else 1.0
    pc = pred & ~ndi.binary_erosion(pred, structure=EIGHT)
    tc = truth & ~ndi.binary_erosion(truth, structure=EIGHT)
    to_truth = ndi.distance_transform_edt(~tc)
    to_pred = ndi.distance_transform_edt(~pc)
    precision = float(np.mean(to_truth[pc] <= 2))
    recall = float(np.mean(to_pred[tc] <= 2))
    bf1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    distance = (float(np.mean(to_truth[pc])) + float(np.mean(to_pred[tc]))) / 2
    return {'boundary_iou': biou, 'boundary_f1': bf1, 'contour_distance': distance, 'complete_miss': False}


def score(prob, truth, weak, rows, threshold):
    pred = prob >= threshold
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    weak_tp = int(np.count_nonzero(pred & weak))
    weak_total = int(np.count_nonzero(weak))
    precision_curve, recall_curve, _ = precision_recall_curve(truth.ravel(), prob.ravel())
    ranking = {
        'average_precision': float(average_precision_score(truth.ravel(), prob.ravel())),
        'trapezoidal_pr_auc': float(auc(recall_curve[::-1], precision_curve[::-1])),
        'precision_at_recall_0_50': float(np.max(precision_curve[recall_curve >= 0.50])) if np.any(recall_curve >= 0.50) else None,
        'recall_at_precision_0_50': float(np.max(recall_curve[precision_curve >= 0.50])) if np.any(precision_curve >= 0.50) else None,
    }
    positives = []
    component_sizes = []
    group_fp = {}
    for i, row in enumerate(rows):
        b = boundary_scores(pred[i], truth[i])
        if b is not None:
            positives.append(b)
        false_pixels = pred[i] & ~truth[i]
        labelled, count = ndi.label(false_pixels, structure=EIGHT)
        if count:
            component_sizes.extend(np.bincount(labelled.ravel())[1:].tolist())
        group = row['formal_source_id']
        value = group_fp.setdefault(group, {'fp_pixels': 0, 'fp_components': 0, 'truth_positive': False})
        value['fp_pixels'] += int(np.count_nonzero(false_pixels))
        value['fp_components'] += int(count)
        value['truth_positive'] |= bool(truth[i].any())
    negatives = [v for v in group_fp.values() if not v['truth_positive']]
    positive_distance = [x['contour_distance'] for x in positives if x['contour_distance'] is not None]
    boundary = {
        'positive_images': len(positives),
        'boundary_iou_macro': float(np.mean([x['boundary_iou'] for x in positives])),
        'boundary_f1_macro': float(np.mean([x['boundary_f1'] for x in positives])),
        'mean_contour_distance_nonempty': float(np.mean(positive_distance)) if positive_distance else None,
        'complete_miss_images': sum(x['complete_miss'] for x in positives),
    }
    components = {
        'all_image_fp_components': len(component_sizes),
        'median_component_size_pixels': float(np.median(component_sizes)) if component_sizes else None,
        'largest_component_pixels': max(component_sizes, default=0),
        'crack_negative_source_groups': len(negatives),
        'negative_groups_with_any_fp': sum(x['fp_pixels'] > 0 for x in negatives),
        'negative_group_fp_pixels': sum(x['fp_pixels'] for x in negatives),
        'negative_group_fp_components': sum(x['fp_components'] for x in negatives),
    }
    return {'threshold': threshold, 'tp': tp, 'fp': fp, 'fn': fn,
            'dice': 2*tp/(2*tp+fp+fn), 'precision': tp/(tp+fp), 'recall': tp/(tp+fn),
            'weak_visibility_recall': weak_tp/weak_total, 'weak_tp': weak_tp, 'weak_total': weak_total,
            'ranking': ranking, 'boundary': boundary, 'false_positive_components': components}


def main():
    available = [seed for seed in SEEDS if all((RUNS / str(seed) / arm / 'complete.json').is_file() for arm in ARMS)]
    if len(available) != len(SEEDS) and '--partial' not in sys.argv:
        raise RuntimeError(f'Only {len(available)}/{len(SEEDS)} paired seeds complete; use --partial for a provisional check')
    rows = core.records('validation')
    ids = [r['sample_id'] for r in rows]
    loaded = [core.load_one(row) for row in rows]
    truth = np.stack([z[1] for z in loaded])
    weak = np.stack([z[1] & (core.visibility_weights(z[0][0].numpy(), z[1])[1] <= core.WEAK_CUT) for z in loaded])
    results = {}
    for seed in available:
        results[str(seed)] = {}
        for arm in ARMS:
            folder = RUNS / str(seed) / arm
            complete = json.loads((folder / 'complete.json').read_text())
            data = np.load(folder / 'validation_probabilities.npz')
            if data['sample_ids'].tolist() != ids:
                raise RuntimeError(f'Sample order mismatch: {seed} {arm}')
            results[str(seed)][arm] = score(data['probabilities'], truth, weak, rows, complete['validation_selected']['threshold'])
            print(seed, arm, 'Dice', results[str(seed)][arm]['dice'], 'AP', results[str(seed)][arm]['ranking']['average_precision'], flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / 'validation_detailed.json').write_text(json.dumps(results, indent=2))
    if len(available) != len(SEEDS):
        print(f'PROVISIONAL: {len(available)}/5 paired seeds; no final summary written', flush=True)
        return
    fields = [
        ('dice', lambda z: z['dice']),
        ('precision', lambda z: z['precision']),
        ('recall', lambda z: z['recall']),
        ('weak_visibility_recall', lambda z: z['weak_visibility_recall']),
        ('average_precision', lambda z: z['ranking']['average_precision']),
        ('trapezoidal_pr_auc', lambda z: z['ranking']['trapezoidal_pr_auc']),
        ('precision_at_recall_0_50', lambda z: z['ranking']['precision_at_recall_0_50']),
        ('recall_at_precision_0_50', lambda z: z['ranking']['recall_at_precision_0_50']),
        ('boundary_iou_macro', lambda z: z['boundary']['boundary_iou_macro']),
        ('boundary_f1_macro', lambda z: z['boundary']['boundary_f1_macro']),
        ('negative_groups_with_any_fp', lambda z: z['false_positive_components']['negative_groups_with_any_fp']),
        ('negative_group_fp_components', lambda z: z['false_positive_components']['negative_group_fp_components']),
    ]
    summary = {}
    for name, getter in fields:
        pairs = [(getter(results[str(seed)][ARMS[0]]), getter(results[str(seed)][ARMS[1]])) for seed in available]
        diffs = np.array([b-a for a, b in pairs], dtype=float)
        summary[name] = {'baseline_mean': float(np.mean([a for a, _ in pairs])),
                         'sr_mean': float(np.mean([b for _, b in pairs])),
                         'paired_difference_mean': float(np.mean(diffs)),
                         'paired_difference_sample_sd': float(np.std(diffs, ddof=1)),
                         'paired_differences': diffs.tolist()}
    (OUT / 'validation_summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
