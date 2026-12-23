"""Samples frames from a video at a low rate."""
import cv2

SAMPLE_FPS = 1.0  # frames sampled per second of video


def video_info(path):
    """Return (fps, duration_seconds); duration is 0 if unknown."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return fps, (frames / fps if frames > 0 else 0.0)


def sample_frames(path, start_after=-1.0, stop_event=None):
    """Yield (timestamp_seconds, bgr_frame), one per 1/SAMPLE_FPS seconds, after `start_after`."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    k = 0 if start_after < 0 else int(start_after * SAMPLE_FPS + 1e-6) + 1
    try:
        while not (stop_event and stop_event.is_set()):
            idx = round(k * fps / SAMPLE_FPS)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                return
            yield k / SAMPLE_FPS, frame
            k += 1
    finally:
        cap.release()
