import os
from glob import glob

import cv2
import numpy as np
import py_sod_metrics as sod

PRED_ROOT = os.path.join('res', 'MoCA')
GT_ROOT = os.path.join('dataset', 'MoCA-Mask-Pseudo', 'MoCA-Video-Test')
MAX_FILES = 50

sm = sod.Smeasure()
wfm = sod.WeightedFmeasure()
em = sod.Emeasure()

matched = 0
missing_gt = 0

pred_paths = sorted(glob(os.path.join(PRED_ROOT, '*', 'Pred', '*.png')))[:MAX_FILES]
print(f'pred_files_selected={len(pred_paths)}', flush=True)

for idx, pred_path in enumerate(pred_paths, start=1):
    scene = os.path.basename(os.path.dirname(os.path.dirname(pred_path)))
    name = os.path.basename(pred_path)
    gt_path = os.path.join(GT_ROOT, scene, 'GT', name)

    if not os.path.exists(gt_path):
        missing_gt += 1
        continue

    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

    if pred is None or gt is None:
        continue

    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

    sm.step(pred=pred, gt=gt)
    wfm.step(pred=pred, gt=gt)
    em.step(pred=pred, gt=gt)
    matched += 1

    if idx % 25 == 0:
        print(f'processed={idx}', flush=True)

if matched == 0:
    raise SystemExit('No matched prediction/GT pairs found.')

sm_res = float(sm.get_results()['sm'])
wfm_res = float(wfm.get_results()['wfm'])
em_res = em.get_results()['em']
em_adp = float(em_res['adp'])
em_curve = np.asarray(em_res['curve'])
em_mean = float(em_curve.mean())

print(f'matched_pairs={matched}')
print(f'missing_gt={missing_gt}')
print(f'S_measure={sm_res:.6f}')
print(f'Weighted_F_measure={wfm_res:.6f}')
print(f'E_measure_mean={em_mean:.6f}')
print(f'E_measure_adaptive={em_adp:.6f}')
