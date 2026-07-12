from __future__ import print_function, division
import sys
# sys.path.append('lib')
sys.path.append('dataloaders')

import os
import torch
import torch.nn.functional as F
import numpy as np
import logging
import random
import torch.backends.cudnn as cudnn
import pdb
from datetime import datetime
from torchvision.utils import make_grid
from torch.cuda.amp import autocast, GradScaler

from lib import VideoModel_pvtv2 as Network
from dataloaders import video_dataloader
from utils.pyt_utils import load_model
from utils.utils import clip_gradient, adjust_lr
from tensorboardX import SummaryWriter

def extract_boundaries(mask, kernel_size=5):
    """Extract soft boundaries using morphological gradient."""
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=pad)
    return dilated - eroded


def boundary_dice_loss(pred, mask, kernel_size=5):
    pred = torch.sigmoid(pred)
    pred_b = extract_boundaries(pred, kernel_size=kernel_size)
    mask_b = extract_boundaries(mask, kernel_size=kernel_size)
    inter = (pred_b * mask_b).sum(dim=(2, 3))
    union = (pred_b + mask_b).sum(dim=(2, 3))
    dice = 1 - (2.0 * inter + 1.0) / (union + 1.0)
    return dice.mean()


def save_checkpoint(path, model, optimizer, scaler, epoch, best_mae, best_epoch, no_improve_epochs):
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "best_mae": best_mae,
            "best_epoch": best_epoch,
            "no_improve_epochs": no_improve_epochs,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scaler):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"], strict=True)
        if optimizer is not None and checkpoint.get("optimizer_state"):
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scaler is not None and checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        return (
            int(checkpoint.get("epoch", 0)),
            float(checkpoint.get("best_mae", 1.0)),
            int(checkpoint.get("best_epoch", 0)),
            int(checkpoint.get("no_improve_epochs", 0)),
        )
    model = load_model(model=model, model_file=path, is_restore=True)
    return 0, 1.0, 0, 0

def structure_loss(pred, mask):
    """
    loss function (ref: F3Net-AAAI-2020)
    """
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    b_loss = boundary_dice_loss(pred, mask)
    return (wbce + wiou).mean() + b_loss


def train(train_loader, model, optimizer, scaler, epoch, save_path, writer):
    """
    train function
    """
    global step
    model.train()
    loss_all = 0
    epoch_step = 0
    try:
        for i, data_blob in enumerate(train_loader, start=1):
            optimizer.zero_grad()

            images = [x.cuda() for x in data_blob[0]]
            gts = data_blob[1].cuda()
            with autocast(enabled=opt.amp):
                preds1, preds2, pred = model(images)

                loss1 = structure_loss(preds1[0], gts) + structure_loss(preds1[1], gts) + structure_loss(preds1[2], gts) 
                loss2 = structure_loss(preds2[0], gts) + structure_loss(preds2[1], gts) + structure_loss(preds2[2], gts) 
                loss_final = structure_loss(pred, gts) + structure_loss(preds1[3], gts) + structure_loss(preds2[3], gts)

                loss = loss1 + loss2 + loss_final

            if opt.amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                clip_gradient(optimizer, opt.clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                clip_gradient(optimizer, opt.clip)
                optimizer.step()

            step += 1
            epoch_step += 1
            loss_all += loss.data

            if i % 1 == 0 or i == total_step or i == 1:
                print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} Loss1: {:.4f} Loss2: {:0.4f} Loss_final: {:0.4f}'.
                      format(datetime.now(), epoch, opt.epoch, i, total_step, loss.data, loss1.data, loss2.data,  loss_final.data))
                logging.info(
                    '[Train Info]:Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} Loss1: {:.4f}  Loss2: {:0.4f} Loss_final: {:0.4f}'.
                     format(epoch, opt.epoch, i, total_step, loss.data, loss1.data, loss2.data,  loss_final.data))
                # TensorboardX-Loss
                writer.add_scalars('Loss_Statistics',
                                   {'Loss1': loss1.data, 'Loss2': loss2.data, 'Loss_final': loss_final.data,
                                    'Loss_total': loss.data},
                                   global_step=step)
                # Tensorboard image logging can consume a lot of host RAM; throttle and fail gracefully.
                if opt.tb_image_interval > 0 and step % opt.tb_image_interval == 0:
                    try:
                        grid_image = make_grid(images[0].detach().cpu(), 1, normalize=True)
                        writer.add_image('RGB', grid_image, step)
                        grid_image = make_grid(gts[0].detach().cpu(), 1, normalize=True)
                        writer.add_image('GT', grid_image, step)

                        res = torch.sigmoid(preds1[3][0].detach()).squeeze().cpu().float()
                        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                        writer.add_image('Pred_01', res, step, dataformats='HW')

                        res = torch.sigmoid(preds2[3][0].detach()).squeeze().cpu().float()
                        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                        writer.add_image('Pred_02', res, step, dataformats='HW')

                        res = torch.sigmoid(pred[0].detach()).squeeze().cpu().float()
                        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                        writer.add_image('Pred_final', res, step, dataformats='HW')
                    except Exception as e:
                        logging.warning('[Train Warn]: skipped TensorBoard image logging at step %d due to: %s', step, str(e))

        loss_all /= epoch_step
        logging.info('[Train Info]: Epoch [{:03d}/{:03d}], Loss_AVG: {:.4f}'.format(epoch, opt.epoch, loss_all))
        writer.add_scalar('Loss-epoch', loss_all, global_step=epoch)
        # Keep only the latest checkpoint to control disk usage.
        torch.save(model.state_dict(), save_path + 'Net_epoch_latest.pth')
    except KeyboardInterrupt:
        print('Keyboard Interrupt: save model and exit.')
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        torch.save(model.state_dict(), save_path + 'Net_epoch_latest.pth')
        print('Save checkpoints successfully!')
        raise


def val(test_loader, model, epoch, save_path, writer):
    """
    validation function
    """
    global best_mae, best_epoch
    model.eval()
    with torch.no_grad():
        mae_sum = 0
        for i in range(test_loader.size):
            images, gt, name, scene = test_loader.load_data()
            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            images = [x.cuda() for x in images]

            _,_,res = model(images)

            res = F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)
            res = res.sigmoid().data.cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])

        mae = mae_sum / test_loader.size
        writer.add_scalar('MAE', torch.tensor(mae), global_step=epoch)
        print('Epoch: {}, MAE: {}, bestMAE: {}, bestEpoch: {}.'.format(epoch, mae, best_mae, best_epoch))
        improved = False
        if epoch == 1:
            best_mae = mae
            best_epoch = epoch
            torch.save(model.state_dict(), save_path + 'Net_epoch_best.pth')
            improved = True
        else:
            if mae < best_mae:
                best_mae = mae
                best_epoch = epoch
                torch.save(model.state_dict(), save_path + 'Net_epoch_best.pth')
                print('Save state_dict successfully! Best epoch:{}.'.format(epoch))
                improved = True
        logging.info(
            '[Val Info]:Epoch:{} MAE:{} bestEpoch:{} bestMAE:{}'.format(epoch, mae, best_epoch, best_mae))
        return mae, improved

def freeze_network(model):
    for name, p in model.named_parameters():
        if "fusion_conv" not in name:
            p.requires_grad = False

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=200, help='epoch number')
    parser.add_argument('--trainsplit', type=str, default='TrainDataset_per_sq', help='train from checkpoints')
    parser.add_argument('--testsplit', type=str, default='TestDataset_per_sq', help='validation split name')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--batchsize', type=int, default=36, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=352, help='training dataset size')
    parser.add_argument('--train_fraction', type=float, default=1.0, help='fraction of train data to use (0,1]')
    parser.add_argument('--test_fraction', type=float, default=1.0, help='fraction of validation/test data to use (0,1]')
    parser.add_argument('--amp', action='store_true', default=False, help='use mixed precision training')
    parser.add_argument('--patience', type=int, default=0, help='early stop after N epochs without MAE improvement (0 disables)')
    parser.add_argument('--threads', type=int, default=0, help='dataloader worker count; use 0 on Windows for stability')
    parser.add_argument('--tb_image_interval', type=int, default=200, help='log TensorBoard images every N train steps (0 disables image logging)')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float, default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int, default=50, help='every n epochs decay learning rate')
    parser.add_argument('--pretrained_cod10k', default=None,
                        help='path to the pretrained Swin Transformer')

    parser.add_argument('--resume', type=str, default='', help='train from checkpoints')
    parser.add_argument('--cuda', type=int, default=1, help='use cuda? Default=True')
    parser.add_argument('--seed', type=int, default=2021, help='random seed to use. Default=123')
    parser.add_argument('--dataset',  type=str, default='MoCA')
    parser.add_argument('--save_path', type=str,default='./snapshot/MoCA/',
                        help='the path to save model and log')
    parser.add_argument('--valonly', action='store_true', default=False, help='skip training during training')
    opt = parser.parse_args()

    if not (0 < opt.train_fraction <= 1.0):
        raise ValueError('train_fraction must be in (0, 1].')
    if not (0 < opt.test_fraction <= 1.0):
        raise ValueError('test_fraction must be in (0, 1].')

    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opt.seed)

    cuda = opt.cuda
    if cuda and not torch.cuda.is_available():
        raise Exception("No GPU found, please run without --cuda")

    # build the model
    model = Network(opt).cuda()
    # pdb.set_trace()

    if os.path.exists(opt.resume):
        print('Loading checkpoint from: {0}'.format(opt.resume))
    else:
        print("Cannot find model file at {}".format(opt.resume))

    #freeze_network(model)
    optimizer = torch.optim.Adam(model.parameters(), opt.lr)
    scaler = GradScaler(enabled=opt.amp)

    save_path = opt.save_path
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # load data
    print('===> Loading datasets')

    train_loader, val_loader = video_dataloader(opt)
    total_step = len(train_loader)

    # logging
    logging.basicConfig(filename=save_path + 'log.log',
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')
    logging.info("Network-Train")
    logging.info('Config: epoch: {}; lr: {}; batchsize: {}; trainsize: {}; clip: {}; decay_rate: {}; load: {}; '
                 'save_path: {}; decay_epoch: {}'.format(opt.epoch, opt.lr, opt.batchsize, opt.trainsize, opt.clip,
                                                         opt.decay_rate, opt.resume, save_path, opt.decay_epoch))

    step = 0
    writer = SummaryWriter(save_path + 'summary')
    best_mae = 1
    best_epoch = 0
    no_improve_epochs = 0
    start_epoch = 1

    if os.path.exists(opt.resume):
        start_epoch, best_mae, best_epoch, no_improve_epochs = load_checkpoint(
            opt.resume, model, optimizer, scaler
        )
        if start_epoch < 1:
            start_epoch = 1

    print("Start train...")
    for epoch in range(start_epoch, opt.epoch):
        cur_lr = adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        writer.add_scalar('learning_rate', cur_lr, global_step=epoch)
        if not opt.valonly:
            train(train_loader, model, optimizer, scaler, epoch, save_path, writer)
        _, improved = val(val_loader, model, epoch, save_path, writer)

        if improved:
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if opt.patience > 0 and no_improve_epochs >= opt.patience:
            print('Early stopping at epoch {} (no improvement for {} epochs).'.format(epoch, opt.patience))
            break

        save_checkpoint(
            os.path.join(save_path, 'Net_epoch_latest_ckpt.pth'),
            model,
            optimizer,
            scaler,
            epoch,
            best_mae,
            best_epoch,
            no_improve_epochs,
        )
