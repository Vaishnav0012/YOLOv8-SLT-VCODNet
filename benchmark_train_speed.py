import time
from types import SimpleNamespace

import torch

from dataloaders.video_list import get_loader
from lib import VideoModel_pvtv2 as Network
from train_video import structure_loss


def run_benchmark(batch_size, warmup_steps=1, measure_steps=5):
    args = SimpleNamespace(
        dataset="MoCA",
        batchsize=batch_size,
        trainsize=288,
        trainsplit="TrainDataset_per_sq",
        testsplit="MoCA-Video-Test",
        pretrained_cod10k="snapshot/snapshot/Net_epoch_best_cod10k.pth",
        pvtv2_pretrained=False,
        amp=True,
    )

    train_loader = get_loader(
        dataset=args.dataset,
        batchsize=args.batchsize,
        trainsize=args.trainsize,
        train_split=args.trainsplit,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    model = Network(args).cuda()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), 1e-4)

    total_steps = warmup_steps + measure_steps
    measured = []

    print(f"BENCHMARK_BATCH_SIZE={batch_size}")
    print(f"TRAIN_DATASET_LEN={len(train_loader.dataset)}")
    print(f"ITERATIONS_PER_EPOCH={len(train_loader)}")

    for i, data_blob in enumerate(train_loader, start=1):
        if i > total_steps:
            break

        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        images = [x.cuda(non_blocking=True) for x in data_blob[0]]
        gts = data_blob[1].cuda(non_blocking=True)

        preds1, preds2, pred = model(images)

        loss1 = structure_loss(preds1[0], gts) + structure_loss(preds1[1], gts) + structure_loss(preds1[2], gts)
        loss2 = structure_loss(preds2[0], gts) + structure_loss(preds2[1], gts) + structure_loss(preds2[2], gts)
        loss_final = structure_loss(pred, gts) + structure_loss(preds1[3], gts) + structure_loss(preds2[3], gts)
        loss = loss1 + loss2 + loss_final

        loss.backward()
        optimizer.step()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        if i > warmup_steps:
            measured.append(dt)

        print(f"STEP={i}/{total_steps} SEC={dt:.4f} LOSS={float(loss.detach().cpu()):.4f}")

    if not measured:
        raise RuntimeError("No measured steps were collected.")

    avg_sec = sum(measured) / len(measured)
    print(f"AVG_SEC_PER_ITER={avg_sec:.4f}")

    return avg_sec, len(train_loader)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Cannot run GPU benchmark.")

    torch.backends.cudnn.benchmark = True

    chosen_bs = None
    avg_sec = None
    iter_per_epoch = None

    for bs in [1]:
        try:
            torch.cuda.empty_cache()
            avg_sec, iter_per_epoch = run_benchmark(batch_size=bs)
            chosen_bs = bs
            break
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "out of memory" in msg or "cuda" in msg:
                print(f"BATCH_SIZE_{bs}_FAILED={exc}")
                continue
            raise

    if chosen_bs is None:
        raise RuntimeError("Benchmark failed for batch sizes 8, 6, and 4.")

    # train_video.py loops epoch in range(1, opt.epoch), default opt.epoch=200 -> 199 epochs.
    epochs = 199
    total_train_seconds = avg_sec * iter_per_epoch * epochs
    print(f"CHOSEN_BATCH_SIZE={chosen_bs}")
    print(f"EST_FULL_TRAIN_HOURS={total_train_seconds / 3600:.2f}")
    print(f"EST_FULL_TRAIN_DAYS={total_train_seconds / 86400:.2f}")


if __name__ == "__main__":
    main()
