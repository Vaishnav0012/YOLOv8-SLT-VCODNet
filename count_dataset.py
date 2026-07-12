import os
from glob import glob

root = r"e:\Mini Project\SLT-Net Project\SLT-Net-master\Dataset\MoCA_Video"
counts = {}
for split in ["TrainDataset_per_sq", "TestDataset_per_sq"]:
    split_root = os.path.join(root, split)
    seqs = [d for d in glob(os.path.join(split_root, "*")) if os.path.isdir(d)]
    total_imgs = 0
    total_gt = 0
    for seq in seqs:
        imgs = glob(os.path.join(seq, "Imgs", "*.jpg")) + glob(os.path.join(seq, "Imgs", "*.png"))
        gts = glob(os.path.join(seq, "GT", "*.png")) + glob(os.path.join(seq, "GT", "*.jpg"))
        total_imgs += len(imgs)
        total_gt += len(gts)
    counts[split] = (len(seqs), total_imgs, total_gt)

print(counts)
