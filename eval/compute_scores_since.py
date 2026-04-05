import argparse
import os
from datetime import datetime
from glob import glob

import cv2
import numpy as np
import py_sod_metrics as sod


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--pred_root', default=os.path.join('res', 'MoCA'))
    p.add_argument('--gt_root', default=os.path.join('dataset', 'MoCA-Mask-Pseudo', 'MoCA-Video-Test'))
    p.add_argument('--since', required=True, help='Timestamp in format YYYY-MM-DD HH:MM:SS')
    p.add_argument('--out', default=os.path.join('eval', 'Result', 'MoCA-Mask_eva', 'python_metrics_latest.txt'))
    return p.parse_args()


def main():
    args = parse_args()
    since_dt = datetime.strptime(args.since, '%Y-%m-%d %H:%M:%S')
    since_ts = since_dt.timestamp()

    all_preds = sorted(glob(os.path.join(args.pred_root, '*', 'Pred', '*.png')))
    pred_paths = [p for p in all_preds if os.path.getmtime(p) >= since_ts]

    print(f'pred_files_since={len(pred_paths)}', flush=True)

    sm = sod.Smeasure()
    wfm = sod.WeightedFmeasure()
    em = sod.Emeasure()

    matched = 0
    missing_gt = 0

    for idx, pred_path in enumerate(pred_paths, start=1):
        scene = os.path.basename(os.path.dirname(os.path.dirname(pred_path)))
        name = os.path.basename(pred_path)
        gt_path = os.path.join(args.gt_root, scene, 'GT', name)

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

        if idx % 200 == 0:
            print(f'processed={idx}, matched={matched}', flush=True)

    if matched == 0:
        raise SystemExit('No matched prediction/GT pairs found in selected time window.')

    sm_res = float(sm.get_results()['sm'])
    wfm_res = float(wfm.get_results()['wfm'])
    em_res = em.get_results()['em']
    em_adp = float(em_res['adp'])
    em_curve = np.asarray(em_res['curve'])
    em_mean = float(em_curve.mean())
    em_max = float(em_curve.max())

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(f'since={args.since}\n')
        f.write(f'pred_files_since={len(pred_paths)}\n')
        f.write(f'matched_pairs={matched}\n')
        f.write(f'missing_gt={missing_gt}\n')
        f.write(f'S_measure={sm_res:.6f}\n')
        f.write(f'Weighted_F_measure={wfm_res:.6f}\n')
        f.write(f'E_measure_mean={em_mean:.6f}\n')
        f.write(f'E_measure_max={em_max:.6f}\n')
        f.write(f'E_measure_adaptive={em_adp:.6f}\n')

    print(f'matched_pairs={matched}', flush=True)
    print(f'missing_gt={missing_gt}', flush=True)
    print(f'S_measure={sm_res:.6f}', flush=True)
    print(f'Weighted_F_measure={wfm_res:.6f}', flush=True)
    print(f'E_measure_mean={em_mean:.6f}', flush=True)
    print(f'E_measure_max={em_max:.6f}', flush=True)
    print(f'E_measure_adaptive={em_adp:.6f}', flush=True)
    print(f'saved_report={args.out}', flush=True)


if __name__ == '__main__':
    main()
