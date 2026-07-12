CUDA_VISIBLE_DEVICES=0 python train_video.py --dataset='MoCA' --batchsize=1 --trainsize 288 --lr 1e-6 --epoch 200 --patience 15 --amp \
                       --pretrained_cod10k='snapshot/snapshot/Net_epoch_best_cod10k.pth' \
                       --save_path='./snapshot/MoCA_short_1e-6/' 