"""
main.py
-------
FastAPI backend for RestorePlay. Two capabilities:
  - POST /denoise            -> synchronous, single image, fast (~1-2s)
  - POST /denoise-video      -> starts an async job, returns a job_id immediately
  - GET  /status/{job_id}    -> poll this until status == "done" or "error"
  - GET  /result/{job_id}    -> once done, fetch the processed video file

No database: job state lives in a plain in-memory dict. That's fine because
Render's free tier runs a single instance and jobs are short-lived by design
(if the server restarts mid-job, the user just re-uploads - acceptable for
a demo tool with no accounts).

Run locally:   uvicorn main:app --reload --port 8000
Run on Render: uvicorn main:app --host 0.0.0.0 --port $PORT
"""

import io
import os
import time
import uuid
import shutil
import tempfile
import traceback

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from PIL import Image
import cv2
import imageio_ffmpeg

from inference import denoise_array, get_model

app = FastAPI(title="RestorePlay Denoising API")

# Allow the AI Studio frontend (any origin, since this is a stateless public demo
# with no auth/cookies at risk) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- In-memory job store (NOT a database - see module docstring) ----
# job_id -> {"status": "processing"|"done"|"error", "progress": 0-100,
#            "message": str, "result_path": str|None}
JOBS = {}

MAX_VIDEO_SECONDS = 12
MAX_VIDEO_MB = 25


@app.get("/health")
def health():
    """Cheap endpoint the frontend can ping to check for cold-start wakeup."""
    return {"status": "ok"}


@app.get("/warmup")
def warmup():
    """Explicitly loads the model into memory - call this once on app load
    so the FIRST real user request isn't the one paying the load-time cost."""
    try:
        get_model()
        return {"status": "model loaded"}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


# ---------------------------------------------------------------------------
# IMAGE: synchronous, fast
# ---------------------------------------------------------------------------
@app.post("/denoise")
async def denoise_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image file.")

    arr = np.array(img)
    try:
        result = denoise_array(arr)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    out_img = Image.fromarray(result)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


# ---------------------------------------------------------------------------
# VIDEO: async job pattern (start -> poll status -> fetch result)
# ---------------------------------------------------------------------------
def _process_video_job(job_id: str, input_path: str):
    try:
        JOBS[job_id]["status"] = "processing"
        JOBS[job_id]["message"] = "Reading video..."

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError("Could not open uploaded video.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames = []
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        cap.release()

        if not frames:
            raise RuntimeError("No frames could be read from the video.")

        JOBS[job_id]["message"] = f"Processing {len(frames)} frames..."

        # Each frame is denoised with the SAME tiled inference used for photos -
        # this matters because video frames are full-resolution too, and would
        # hit the identical scale-mismatch problem if fed whole to the model.
        denoised_frames = []
        total = len(frames)
        for i, frame in enumerate(frames):
            denoised_frames.append(denoise_array(frame))
            if (i + 1) % 5 == 0 or (i + 1) == total:
                pct = int(100 * (i + 1) / total)
                JOBS[job_id]["progress"] = pct
                JOBS[job_id]["message"] = f"Denoised {i + 1}/{total} frames"

        orig_hw = (frames[0].shape[0], frames[0].shape[1])
        JOBS[job_id]["message"] = "Encoding output video..."

        out_path = input_path + "_denoised.mp4"
        writer = imageio_ffmpeg.write_frames(
            out_path, size=(orig_hw[1], orig_hw[0]), fps=fps, codec="libx264",
            pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1,
        )
        writer.send(None)
        for f in denoised_frames:
            writer.send(np.ascontiguousarray(f))
        writer.close()

        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["progress"] = 100
        JOBS[job_id]["message"] = "Ready"
        JOBS[job_id]["result_path"] = out_path

    except Exception as e:
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["message"] = f"{e}"
        traceback.print_exc()
    finally:
        # clean up the raw upload (keep only the denoised output)
        if os.path.exists(input_path):
            os.remove(input_path)


@app.post("/denoise-video")
async def denoise_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="File must be a video.")

    raw = await file.read()
    size_mb = len(raw) / 1e6
    if size_mb > MAX_VIDEO_MB:
        raise HTTPException(
            status_code=413,
            detail=f"Video too large ({size_mb:.1f} MB). Limit is {MAX_VIDEO_MB} MB - "
                   f"please upload a shorter clip.",
        )

    job_id = str(uuid.uuid4())
    tmp_dir = tempfile.mkdtemp(prefix="restoreplay_")
    input_path = os.path.join(tmp_dir, f"{job_id}_input.mp4")
    with open(input_path, "wb") as f:
        f.write(raw)

    # quick duration check using opencv before committing to a background job
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = n_frames / fps if fps else 0
    cap.release()
    if duration > MAX_VIDEO_SECONDS:
        os.remove(input_path)
        raise HTTPException(
            status_code=413,
            detail=f"Video is {duration:.1f}s long. Limit is {MAX_VIDEO_SECONDS}s - "
                   f"please upload a shorter clip.",
        )

    JOBS[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": "Queued...",
        "result_path": None,
        "created_at": time.time(),
    }
    background_tasks.add_task(_process_video_job, job_id, input_path)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id.")
    return {
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
    }


@app.get("/result/{job_id}")
def job_result(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id.")
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail=f"Job not ready yet (status: {job['status']}).")
    if not job["result_path"] or not os.path.exists(job["result_path"]):
        raise HTTPException(status_code=410, detail="Result file no longer available.")
    return FileResponse(job["result_path"], media_type="video/mp4")


# ---- simple periodic cleanup of stale jobs (older than 1 hour) ----
@app.on_event("startup")
def _startup_note():
    print("RestorePlay backend starting. Model will lazy-load on first /denoise call.")
    print("Call GET /warmup right after deploy to pre-load the model.")
