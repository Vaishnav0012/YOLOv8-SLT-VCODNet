import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from run_user_video import run_pipeline

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "user_results" / "uploads"
OUTPUT_DIR = BASE_DIR / "user_results" / "runs"
CKPT_PATH = BASE_DIR / "snapshot" / "MoCA_fast30_20" / "Net_epoch_best.pth"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="SLT-Net Production API",
    version="1.0.0",
    description="Upload a video and receive SLT-Net segmentation output as a downloadable video.",
)


@app.get("/")
def root():
    return {
        "message": "SLT-Net Production API is live.",
        "health": "/health",
        "predict": "/predict",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "SLT-Net Production API",
        "checkpoint": str(CKPT_PATH.relative_to(BASE_DIR)),
    }


@app.post("/predict")
async def predict_video(
    file: UploadFile = File(...),
    max_frames: int = Query(default=0, ge=0),
    image_size: int = Query(default=320, ge=64, le=640),
    result_ext: str = Query(default=".mp4"),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file name received.")

    allowed_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_exts:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    safe_name = f"{uuid.uuid4().hex}_{Path(file.filename).name}"
    input_path = UPLOAD_DIR / safe_name
    with input_path.open("wb") as out_file:
        shutil.copyfileobj(file.file, out_file)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output_run_dir = OUTPUT_DIR / run_id
    output_run_dir.mkdir(parents=True, exist_ok=True)

    try:
        result_video, masks_dir = run_pipeline(
            video_path=str(input_path),
            ckpt_path=str(CKPT_PATH),
            output_dir=str(output_run_dir),
            image_size=image_size,
            max_frames=None if max_frames <= 0 else max_frames,
            result_ext=result_ext,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    result_path = Path(result_video)
    masks_path = Path(masks_dir)
    
    return JSONResponse(
        status_code=200,
        content={
            "status": "success",
            "input_video": str(input_path.relative_to(BASE_DIR)),
            "output_video": str(result_path.relative_to(BASE_DIR)),
            "masks_dir": str(masks_path.relative_to(BASE_DIR)),
            # FIX APPLIED HERE: Using relative_to(BASE_DIR) instead of .name
            "download_url": f"/download/{result_path.relative_to(BASE_DIR)}", 
            "run_id": run_id,
        },
    )


@app.get("/download/{file_name:path}")
def download_file(file_name: str):
    candidate = (BASE_DIR / file_name).resolve()
    if not str(candidate).startswith(str(BASE_DIR.resolve())):
        raise HTTPException(status_code=403, detail="Access denied.")
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    media_type = "video/mp4" if candidate.suffix.lower() == ".mp4" else "application/octet-stream"
    return FileResponse(candidate, media_type=media_type, filename=candidate.name)


if __name__ == "__main__":
    port = int(os.environ.get("SLT_API_PORT", "8000"))
    import uvicorn

    uvicorn.run("app_api:app", host="0.0.0.0", port=port, reload=False)
