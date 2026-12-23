"""Discovers videos in footage/ (one camera each) and runs one indexing thread per camera."""
import threading
import time
from pathlib import Path

import cv2

from backend import database, detection, embedding, frame_processor, search_engine

FOOTAGE_DIR = Path(__file__).resolve().parent.parent / "footage"
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".m4v", ".avi", ".mkv"}
CHECKPOINT_SECONDS = 15

cameras = {}                      # name -> Camera
_stop = threading.Event()
_store_lock = threading.Lock()    # makes "store results + advance progress" atomic vs. checkpoints
_last_checkpoint = time.time()


class Camera:
    def __init__(self, path):
        self.path = path
        self.name = path.stem
        self.fps, self.duration = frame_processor.video_info(path)
        self.last_ts = -1.0
        self.sampled = 0
        self.people = 0
        self.done = False
        self.error = None


def discover():
    FOOTAGE_DIR.mkdir(exist_ok=True)
    cameras.clear()
    for p in sorted(FOOTAGE_DIR.iterdir()):
        if p.suffix.lower() in VIDEO_EXTS and p.stem not in cameras:
            cameras[p.stem] = Camera(p)


def start_indexing():
    for cam in cameras.values():
        cam.last_ts = database.get_progress(cam.name)
        if cam.last_ts >= 0:
            cam.sampled = int(round(cam.last_ts * frame_processor.SAMPLE_FPS)) + 1
        cam.people = database.count_people(cam.name)
        threading.Thread(target=_worker, args=(cam,), daemon=True, name=f"index-{cam.name}").start()


def _worker(cam):
    try:
        for ts, frame in frame_processor.sample_frames(cam.path, cam.last_ts, _stop):
            boxes = detection.detect_people(frame)
            if boxes:
                vectors = embedding.embed_images([detection.crop(frame, b) for b in boxes])
                colors = [detection.dominant_colors(frame, b) for b in boxes]
                frame_file = f"{cam.name}_{int(ts * 1000):08d}.jpg"
                cv2.imwrite(str(database.FRAMES_DIR / frame_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                h, w = frame.shape[:2]
                with _store_lock:
                    ids = database.add_detections(cam.name, ts, frame_file, w, h, boxes, colors)
                    search_engine.add(ids, vectors)
                    cam.people += len(ids)
                    cam.last_ts = ts
                    cam.sampled += 1
            else:
                with _store_lock:
                    cam.last_ts = ts
                    cam.sampled += 1
            _maybe_checkpoint()
        if not _stop.is_set():
            cam.done = True
    except Exception as e:  # keep other cameras running
        cam.error = str(e)
    finally:
        checkpoint()


def checkpoint():
    """Persist the FAISS index and every camera's progress together."""
    global _last_checkpoint
    with _store_lock:
        search_engine.save()
        for cam in cameras.values():
            if cam.last_ts >= 0:
                database.set_progress(cam.name, cam.last_ts)
        _last_checkpoint = time.time()


def _maybe_checkpoint():
    if time.time() - _last_checkpoint > CHECKPOINT_SECONDS:
        checkpoint()


def shutdown():
    _stop.set()
    time.sleep(0.5)
    checkpoint()


def status():
    cams = []
    for c in cameras.values():
        pct = 100.0 if c.done else (min(99.0, 100.0 * c.last_ts / c.duration) if c.duration > 0 and c.last_ts >= 0 else 0.0)
        cams.append({"name": c.name, "progress": round(pct, 1), "frames": c.sampled,
                     "people": c.people, "done": c.done, "error": c.error})
    return {
        "models_ready": embedding.is_ready() and detection._model is not None,
        "indexing_done": bool(cams) and all(c["done"] for c in cams),
        "frames": sum(c["frames"] for c in cams),
        "people": sum(c["people"] for c in cams),
        "progress": round(sum(c["progress"] for c in cams) / len(cams), 1) if cams else 0.0,
        "cameras": cams,
    }
