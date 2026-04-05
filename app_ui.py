import os
import shutil
from datetime import datetime

import gradio as gr

from run_user_video import run_pipeline


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def run_from_upload(video_file, max_frames, image_size, ckpt_path):
    if not video_file:
        raise gr.Error("Please upload a video first.")

    # Gradio may return either a filepath string or a file-like dict/object depending on version.
    if isinstance(video_file, dict):
        video_file = video_file.get("path") or video_file.get("name")
    elif hasattr(video_file, "name"):
        video_file = video_file.name

    if not isinstance(video_file, str) or not os.path.exists(video_file):
        raise gr.Error("Uploaded video path is invalid.")

    if not os.path.exists(ckpt_path):
        raise gr.Error("Checkpoint not found: {}".format(ckpt_path))

    uploads_dir = os.path.join("user_results", "uploads")
    ensure_dir(uploads_dir)

    base_name = os.path.basename(video_file)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    local_video = os.path.join(uploads_dir, "{}_{}".format(timestamp, base_name))
    shutil.copy2(video_file, local_video)

    out_dir = os.path.join("user_results", "runs", timestamp)
    ensure_dir(out_dir)

    try:
        result_video, masks_dir = run_pipeline(
            video_path=local_video,
            ckpt_path=ckpt_path,
            output_dir=out_dir,
            image_size=int(image_size),
            max_frames=int(max_frames) if max_frames is not None and int(max_frames) > 0 else None,
            result_ext=".mp4",
        )
    except Exception as exc:
        raise gr.Error("Inference failed: {}".format(exc))

    info = "Result video: {}\nMasks folder: {}".format(result_video, masks_dir)
    return result_video, info


def build_ui():
    with gr.Blocks(title="SLT-Net Video Inference") as demo:
        gr.Markdown("# SLT-Net Video Inference UI")
        gr.Markdown("Upload a video, run inference, and preview the output video here.")

        with gr.Row():
            video_input = gr.File(label="Upload Video", file_types=["video"], type="filepath")
            output_video = gr.Video(label="Output Video")

        with gr.Row():
            max_frames = gr.Number(value=0, precision=0, label="Max Frames (0 = full video)")
            image_size = gr.Number(value=320, precision=0, label="Image Size")

        ckpt_path = gr.Textbox(
            value="snapshot/MoCA_fast30_20/Net_epoch_best.pth",
            label="Checkpoint Path",
        )

        run_btn = gr.Button("Run Inference", variant="primary")
        log_box = gr.Textbox(label="Run Details", lines=4)

        run_btn.click(
            fn=run_from_upload,
            inputs=[video_input, max_frames, image_size, ckpt_path],
            outputs=[output_video, log_box],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    port = int(os.environ.get("SLT_UI_PORT", "7861"))
    app.launch(server_name="127.0.0.1", server_port=port, share=False)
