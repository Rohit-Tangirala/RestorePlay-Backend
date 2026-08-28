# RestorePlay Backend — Deploy to Render

This is the ONLY piece that actually runs your trained model. Everything AI Studio
builds (frontend + its Node proxy) calls into this.

## Files
- `main.py` — the FastAPI app (endpoints)
- `inference.py` — model loading + the actual denoise logic
- `requirements.txt` — dependencies Render installs

## Before deploying: add your trained model
1. Finish training in Colab (`train_colordenoisenet_v2.py`).
2. Download `color_denoisenet_v2.keras`.
3. Put it at `model/color_denoisenet_v2.keras` in this project (create the `model/`
   folder if it doesn't exist).
4. Commit it to git along with everything else. It's just a file — no special
   handling needed as long as it's not absurdly large (should be a few MB to
   low tens of MB for this architecture).

## Deploy steps (Render)
1. Push this whole folder to a GitHub repo.
2. On Render: New -> Web Service -> connect that repo.
3. Environment: Python 3.
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
6. Deploy. Render gives you a URL like `https://your-service.onrender.com`.
7. **Immediately hit `https://your-service.onrender.com/warmup`** once after each
   deploy/wake-up — this loads the model into memory ahead of the first real
   user request, so they don't eat the load-time cost.

## Endpoints (this is what you tell AI Studio's backend to call)
- `GET /health` — liveness check, use this to detect cold-start wakeup
- `GET /warmup` — pre-loads the model
- `POST /denoise` — form-data field `file` (an image) -> returns a PNG
- `POST /denoise-video` — form-data field `file` (a video, max 12s / 25MB) ->
  returns `{"job_id": "..."}` immediately
- `GET /status/{job_id}` — returns `{"status": "...", "progress": 0-100, "message": "..."}`
  (status is one of `queued`, `processing`, `done`, `error`)
- `GET /result/{job_id}` — once status is `done`, returns the processed mp4

## Local test before deploying
```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
# in another terminal:
curl -X POST http://localhost:8000/denoise -F "file=@some_photo.jpg" -o out.png
```

## Known limits (by design, not bugs)
- No database — job state is an in-memory dict. If Render restarts your
  service mid-job, that job is lost; the user just re-uploads. Fine for a
  no-accounts demo tool.
- Videos capped at 12 seconds / 25MB (edit `MAX_VIDEO_SECONDS` /
  `MAX_VIDEO_MB` in `main.py` if you need different limits, but longer clips
  risk hitting Render's request/worker timeout on the free tier).
- Free tier cold starts: first request after idling can take 30-60s just to
  wake the container, before your model even loads. That's Render, not you.
