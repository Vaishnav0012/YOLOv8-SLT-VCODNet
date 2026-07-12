import argparse
import os
from types import SimpleNamespace

import cv2
import numpy as np
import imageio.v2 as imageio
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from lib import VideoModel_pvtv2 as ShortTermModel


def load_checkpoint(model, ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model_keys = list(model.state_dict().keys())
    ckpt_keys = list(checkpoint.keys())

    model_has_module = len(model_keys) > 0 and model_keys[0].startswith("module.")
    ckpt_has_module = len(ckpt_keys) > 0 and ckpt_keys[0].startswith("module.")

    if ckpt_has_module and not model_has_module:
        checkpoint = {k.replace("module.", "", 1): v for k, v in checkpoint.items()}
    elif model_has_module and not ckpt_has_module:
        checkpoint = {"module." + k: v for k, v in checkpoint.items()}

    missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
    print("Loaded checkpoint:", ckpt_path)
    print("Missing keys:", len(missing_keys), "Unexpected keys:", len(unexpected_keys))


def build_short_model(ckpt_path, image_size, device):
    args = SimpleNamespace(trainsize=image_size, pretrained_cod10k=None, pvtv2_pretrained=False)
    model = ShortTermModel(args)
    load_checkpoint(model, ckpt_path, device)
    model.to(device)
    model.eval()
    return model


def read_video_frames(video_path, max_frames=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        cap = None

    fps = 25.0
    if cap is not None:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0

    frames = []
    if cap is not None:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
            if max_frames is not None and len(frames) >= max_frames:
                break
        cap.release()

    # Fallback decoder for codecs that OpenCV cannot read reliably on some systems.
    if len(frames) == 0:
        try:
            reader = imageio.get_reader(video_path)
            meta = reader.get_meta_data()
            fps_meta = meta.get("fps", None)
            if fps_meta and fps_meta > 0:
                fps = float(fps_meta)
            for idx, frame_rgb in enumerate(reader):
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                frames.append(frame_bgr)
                if max_frames is not None and len(frames) >= max_frames:
                    break
            reader.close()
        except Exception:
            pass

    if len(frames) == 0:
        raise RuntimeError("No readable frames found in video.")

    # The short-term model consumes 3 consecutive frames; pad short clips by repeating the last frame.
    while len(frames) < 3:
        frames.append(frames[-1].copy())

    return frames, fps


def make_transform(image_size):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def frame_to_tensor(frame_bgr, transform, device):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    tensor = transform(pil_image).unsqueeze(0).to(device)
    return tensor


def infer_masks(frames, model, transform, device):
    h, w = frames[0].shape[:2]
    masks = []

    tensors = [frame_to_tensor(frame, transform, device) for frame in frames]

    with torch.no_grad():
        for i in range(len(frames) - 2):
            images = [tensors[i], tensors[i + 1], tensors[i + 2]]
            _, _, pred = model(images)
            pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
            pred = pred.sigmoid().cpu().numpy().squeeze()
            pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
            masks.append((pred * 255).astype(np.uint8))

    while len(masks) < len(frames):
        masks.append(masks[-1].copy())

    return masks


def create_visualization(frame_bgr, mask_u8):
    mask_color = np.zeros_like(frame_bgr)
    mask_color[:, :, 2] = mask_u8
    overlay = cv2.addWeighted(frame_bgr, 0.7, mask_color, 0.3, 0.0)
    mask_bgr = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
    combined = np.hstack([frame_bgr, overlay, mask_bgr])
    return combined


def save_outputs(frames, masks, fps, output_dir, base_name, result_ext=".avi"):
    os.makedirs(output_dir, exist_ok=True)

    masks_dir = os.path.join(output_dir, base_name + "_masks")
    os.makedirs(masks_dir, exist_ok=True)

    h, w = frames[0].shape[:2]
    result_ext = result_ext.lower()

    def _open_writer(ext):
        if ext == ".mp4":
            path = os.path.join(output_dir, base_name + "_result.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        else:
            path = os.path.join(output_dir, base_name + "_result.avi")
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
        wr = cv2.VideoWriter(path, fourcc, fps, (w * 3, h))
        return path, wr

    vis_path, writer = _open_writer(result_ext)
    if not writer.isOpened():
        writer.release()
        vis_path, writer = _open_writer(".avi")

    use_cv2 = writer.isOpened()

    for i, (frame, mask) in enumerate(zip(frames, masks)):
        mask_path = os.path.join(masks_dir, "{:05d}.png".format(i))
        cv2.imwrite(mask_path, mask)

        if use_cv2:
            vis = create_visualization(frame, mask)
            writer.write(vis)

    if use_cv2:
        writer.release()

    if result_ext == ".mp4" and (not use_cv2 or not vis_path.endswith(".mp4")):
        # Ensure browser-friendly output when OpenCV lacks mp4 support.
        vis_path = os.path.join(output_dir, base_name + "_result.mp4")
        try:
            writer = imageio.get_writer(vis_path, fps=fps, codec="libx264")
            for frame, mask in zip(frames, masks):
                vis = create_visualization(frame, mask)
                writer.append_data(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            writer.close()
        except Exception as exc:
            raise RuntimeError(
                "Failed to write mp4 output. Install ffmpeg or enable mp4 codecs. Original error: {}".format(exc)
            )

    if not os.path.exists(vis_path):
        raise RuntimeError("Result video was not created: {}".format(vis_path))
    return vis_path, masks_dir


def run_pipeline(video_path, ckpt_path, output_dir, image_size=352, max_frames=None, result_ext=".avi"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on device:", device)

    frames, fps = read_video_frames(video_path, max_frames=max_frames)
    print("Total frames:", len(frames), "FPS:", fps)

    transform = make_transform(image_size)
    model = build_short_model(ckpt_path, image_size, device)
    masks = infer_masks(frames, model, transform, device)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    return save_outputs(frames, masks, fps, output_dir, base_name, result_ext=result_ext)


def main():
    parser = argparse.ArgumentParser(description="Run SLT-Net short-term inference on a user video")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="snapshot/MoCA_fast30_20/Net_epoch_best.pth",
        help="Path to short-term checkpoint",
    )
    parser.add_argument("--image_size", type=int, default=352, help="Model input size")
    parser.add_argument("--output_dir", type=str, default="user_results", help="Output directory")
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Optional: process only first N frames for quick preview",
    )
    args = parser.parse_args()

    video_path, masks_dir = run_pipeline(
        video_path=args.video,
        ckpt_path=args.ckpt,
        output_dir=args.output_dir,
        image_size=args.image_size,
        max_frames=args.max_frames,
        result_ext=".avi",
    )

    print("Saved result video:", video_path)
    print("Saved masks folder:", masks_dir)


if __name__ == "__main__":
    main()
