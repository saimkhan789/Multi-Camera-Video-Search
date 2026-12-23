"""FastAPI app: serves the camera feeds, indexing status and text search."""
import mimetypes
import re
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend import database, detection, embedding, search_engine, video_manager


# Browsers allow only ~6 connections per site. Sending videos in small pieces keeps many
# looping feeds from holding all of them, which would leave searches waiting forever.
VIDEO_CHUNK = 1024 * 1024


def _boot():
    """Load models and start indexing in the background so the dashboard opens immediately."""
    try:
        detection.load()
        embedding.load()
        video_manager.start_indexing()
    except Exception as e:
        print(f"[boot] failed: {e}")
        boot_error["message"] = str(e)


boot_error = {}


@asynccontextmanager
async def lifespan(app):
    database.init()
    search_engine.load()
    video_manager.discover()
    threading.Thread(target=_boot, daemon=True, name="boot").start()
    yield
    video_manager.shutdown()


app = FastAPI(lifespan=lifespan)
app.mount("/frames", StaticFiles(directory=database.FRAMES_DIR), name="frames")


@app.get("/api/cameras")
def list_cameras():
    return [{"name": c.name, "url": f"/video/{c.path.name}"} for c in video_manager.cameras.values()]


@app.get("/video/{filename}")
def get_video(filename: str, request: Request):
    cam = next((c for c in video_manager.cameras.values() if c.path.name == filename), None)
    if cam is None:
        raise HTTPException(404, "Unknown video")
    media_type = mimetypes.guess_type(filename)[0] or "video/mp4"
    match = re.fullmatch(r"bytes=(\d+)-(\d*)", request.headers.get("range", ""))
    if not match:
        return FileResponse(cam.path, media_type=media_type)
    size = cam.path.stat().st_size
    start = int(match[1])
    if start >= size:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    end = min(int(match[2]) if match[2] else size - 1, start + VIDEO_CHUNK - 1, size - 1)
    if end < start:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    with open(cam.path, "rb") as f:
        f.seek(start)
        data = f.read(end - start + 1)
    return Response(data, status_code=206, media_type=media_type,
                    headers={"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes"})


@app.get("/api/status")
def get_status():
    s = video_manager.status()
    s["error"] = boot_error.get("message")
    return s


@app.get("/api/search")
def search(q: str):
    if not q.strip():
        raise HTTPException(400, "Empty query")
    if not embedding.is_ready():
        raise HTTPException(503, "Models are still loading, try again in a moment")
    return {"query": q, "results": search_engine.search(q.strip())}
