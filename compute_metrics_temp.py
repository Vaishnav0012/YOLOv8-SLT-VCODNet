import os
from glob import glob

import cv2
import numpy as np
import py_sod_metrics as sod

pred_dir = os.path.join("user_results", "Fish_masks")
# Best-guess GT sequence for Fish.mp4
# Change this if you want a different sequence.
gt_dir = os.path.join("Dataset", "MoCA_Video", "TrainDataset_per_sq", "smallfish", "GT")

pred_paths = sorted(glob(os.path.join(pred_dir, "*.png")))
if not pred_paths:
    raise SystemExit(f"No predictions found in {pred_dir}")

gt_paths = sorted(glob(os.path.join(gt_dir, "*.png")))
if not gt_paths:
    raise SystemExit(f"No GT found in {gt_dir}")

pred_names = {os.path.basename(p): p for p in pred_paths}
gt_names = {os.path.basename(p): p for p in gt_paths}
common = sorted(set(pred_names) & set(gt_names))
if common:
    pairs = [(pred_names[n], gt_names[n]) for n in common]
else:
    min_len = min(len(pred_paths), len(gt_paths))
    pairs = list(zip(pred_paths[:min_len], gt_paths[:min_len]))

sm = sod.Smeasure()
wfm = sod.WeightedFmeasure()
em = sod.Emeasure()
matched = 0

for pred_path, gt_path in pairs:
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

if matched == 0:
    raise SystemExit("No matched pairs to score.")

sm_res = float(sm.get_results()["sm"])
wfm_res = float(wfm.get_results()["wfm"])
em_res = em.get_results()["em"]
em_adp = float(em_res["adp"])
em_curve = np.asarray(em_res["curve"])
em_mean = float(em_curve.mean())
em_max = float(em_curve.max())

print(f"matched_pairs={matched}")
print(f"S_measure={sm_res:.6f}")
print(f"Weighted_F_measure={wfm_res:.6f}")
print(f"E_measure_adaptive={em_adp:.6f}")
print(f"E_measure_mean={em_mean:.6f}")
print(f"E_measure_max={em_max:.6f}")
