import os
from glob import glob

import cv2
import numpy as np
import py_sod_metrics as sod

PRED_ROOT = os.path.join('res', 'MoCA')
GT_ROOT = os.path.join('dataset', 'MoCA-Mask-Pseudo', 'MoCA-Video-Test')
OUT_FILE = os.path.join('eval', 'Result', 'MoCA-Mask_eva', 'python_metrics_subset.txt')
MAX_FILES = 120

pred_paths = sorted(glob(os.path.join(PRED_ROOT, '*', 'Pred', '*.png')))[:MAX_FILES]
print(f'pred_files_selected={len(pred_paths)}', flush=True)

sm = sod.Smeasure()
wfm = sod.WeightedFmeasure()
em = sod.Emeasure()

matched = 0
for i, pred_path in enumerate(pred_paths, start=1):
    scene = os.path.basename(os.path.dirname(os.path.dirname(pred_path)))
    name = os.path.basename(pred_path)
    gt_path = os.path.join(GT_ROOT, scene, 'GT', name)
    if not os.path.exists(gt_path):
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

    if i % 30 == 0:
        print(f'processed={i}, matched={matched}', flush=True)

if matched == 0:
    raise SystemExit('No matched pairs for subset metrics.')

s = float(sm.get_results()['sm'])
w = float(wfm.get_results()['wfm'])
er = em.get_results()['em']
em_mean = float(np.asarray(er['curve']).mean())

os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
with open(OUT_FILE, 'w', encoding='utf-8') as f:
    f.write(f'matched_pairs={matched}\n')
    f.write(f'S_measure={s:.6f}\n')
    f.write(f'Weighted_F_measure={w:.6f}\n')
    f.write(f'E_measure_mean={em_mean:.6f}\n')

print(f'matched_pairs={matched}', flush=True)
print(f'S_measure={s:.6f}', flush=True)
print(f'Weighted_F_measure={w:.6f}', flush=True)
print(f'E_measure_mean={em_mean:.6f}', flush=True)
print(f'saved_report={OUT_FILE}', flush=True)
