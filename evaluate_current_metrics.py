import argparse
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from py_sod_metrics import Emeasure, Smeasure, WeightedFmeasure

from dataloaders.video_list import test_dataset
from lib import VideoModel_pvtv2 as Network
from utils.pyt_utils import load_model


def load_checkpoint(model, ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        checkpoint = checkpoint['state_dict']

    model_keys = list(model.state_dict().keys())
    ckpt_keys = list(checkpoint.keys())

    model_has_module = len(model_keys) > 0 and model_keys[0].startswith('module.')
    ckpt_has_module = len(ckpt_keys) > 0 and ckpt_keys[0].startswith('module.')

    if ckpt_has_module and not model_has_module:
        checkpoint = {k.replace('module.', '', 1): v for k, v in checkpoint.items()}
    elif model_has_module and not ckpt_has_module:
        checkpoint = {'module.' + k: v for k, v in checkpoint.items()}

    missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
    print('Loaded checkpoint:', ckpt_path)
    print('Missing keys:', len(missing_keys), 'Unexpected keys:', len(unexpected_keys))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_fraction', type=float, default=1.0, help='fraction of the test split to evaluate')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='evaluation device')
    args_cli = parser.parse_args()

    use_cuda = args_cli.device == 'cuda' and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    print('device=', device)

    args = SimpleNamespace(
        dataset='MoCA',
        trainsize=288,
        pretrained_cod10k='snapshot/MoCA_short_1e-6/Net_epoch_best.pth',
        pvtv2_pretrained=False,
    )

    loader = test_dataset(
        dataset='MoCA',
        split='TestDataset_per_sq',
        testsize=288,
        test_fraction=args_cli.test_fraction,
        test_seed=2021,
    )

    model = Network(args)
    load_checkpoint(model, args.pretrained_cod10k, device)
    model.to(device)
    model.eval()

    sm = Smeasure()
    wfm = WeightedFmeasure()
    em = Emeasure()

    for index in range(loader.size):
        images, gt, names, scene = loader.load_data()
        gt_np = np.asarray(gt, np.uint8)
        if gt_np.max() == 0:
            continue

        images = [tensor.to(device) for tensor in images]
        with torch.no_grad():
            _, _, pred = model(images)
            pred = F.interpolate(pred, size=gt_np.shape, mode='bilinear', align_corners=False)
            pred = pred.sigmoid().cpu().numpy().squeeze()
            pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
            pred = (pred * 255).astype(np.uint8)

        sm.step(pred=pred, gt=gt_np)
        wfm.step(pred=pred, gt=gt_np)
        em.step(pred=pred, gt=gt_np)

        if (index + 1) % 50 == 0:
            print(f'processed={index + 1}/{loader.size}')

    sm_res = float(sm.get_results()['sm'])
    wfm_res = float(wfm.get_results()['wfm'])
    em_res = em.get_results()['em']
    em_adp = float(em_res['adp'])
    em_curve = np.asarray(em_res['curve'])
    em_mean = float(em_curve.mean())
    em_max = float(em_curve.max())

    print(f'matched_pairs={loader.size}')
    print(f'S_measure={sm_res:.6f}')
    print(f'Weighted_F_measure={wfm_res:.6f}')
    print(f'E_measure_mean={em_mean:.6f}')
    print(f'E_measure_max={em_max:.6f}')
    print(f'E_measure_adaptive={em_adp:.6f}')


if __name__ == '__main__':
    main()