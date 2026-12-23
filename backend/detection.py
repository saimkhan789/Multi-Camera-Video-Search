"""YOLO11n person detection and cropping."""
import threading

import cv2
import numpy as np
import torch
from ultralytics import YOLO

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONFIDENCE = 0.4      # minimum person confidence
MIN_BOX_SIZE = 24     # ignore boxes smaller than this (pixels)

_model = None
_lock = threading.Lock()  # one inference at a time; decoding still runs in parallel


def load():
    global _model
    _model = YOLO("yolo11n.pt")  # downloaded automatically on first run


def detect_people(frame):
    """Return a list of (x1, y1, x2, y2) pixel boxes for people in a BGR frame."""
    with _lock:
        result = _model.predict(frame, classes=[0], conf=CONFIDENCE, device=DEVICE, verbose=False)[0]
    h, w = frame.shape[:2]
    boxes = []
    for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy():
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 - x1 >= MIN_BOX_SIZE and y2 - y1 >= MIN_BOX_SIZE:
            boxes.append((x1, y1, x2, y2))
    return boxes


def crop(frame, box):
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]


# ---- body colour (plain OpenCV, no extra model) -------------------------------
COLOR_NAMES = ["black", "white", "gray", "red", "orange", "brown", "yellow", "green", "blue", "purple", "pink"]
# (top, bottom) fractions of the person box where each garment is expected
REGIONS = {"head": (0.0, 0.14), "upper": (0.18, 0.50), "lower": (0.55, 0.92)}
CLOSEUP_REGIONS = {"head": (0.0, 0.35), "upper": (0.50, 0.95)}  # box shows head and shoulders only


def _classify(hsv):
    """HSV pixels (n, 3) -> indexes into COLOR_NAMES. Hue limits were tuned on the shop footage."""
    h, s, v = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    c = COLOR_NAMES.index
    red = (h <= 4) | (h >= 160)
    orange = (h >= 5) & (h <= 19)
    green = (h >= 34) & (h <= 99)
    idx = np.full(len(h), c("purple"))
    idx[(h >= 100) & (h <= 130)] = c("blue")
    idx[green] = c("green")
    idx[(h >= 20) & (h <= 33)] = c("yellow")
    idx[orange] = c("orange")
    idx[orange & (v < 110)] = c("brown")
    idx[red] = c("red")
    idx[red & (s < 110) & (v > 200)] = c("pink")
    idx[s < 32] = c("gray")
    idx[(s < 40) & (v > 175)] = c("white")
    idx[(v < 60) & ~(green & (s >= 40))] = c("black")  # dark green uniforms stay green
    idx[v < 35] = c("black")
    return idx


def dominant_colors(frame, box):
    """Return the main colour(s) per region, strongest first, e.g. {"head": "black", "upper": "red", "lower": "black,gray"}."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    regions = REGIONS if h >= 1.5 * w else CLOSEUP_REGIONS
    out = {name: "" for name in REGIONS}
    for name, (top, bottom) in regions.items():
        region = frame[int(y1 + top * h):int(y1 + bottom * h), int(x1 + 0.25 * w):int(x2 - 0.25 * w)]
        if region.shape[0] < 4 or region.shape[1] < 4:
            continue
        region = cv2.resize(region, (24, 24), interpolation=cv2.INTER_AREA)
        idx = _classify(cv2.cvtColor(region, cv2.COLOR_BGR2HSV).reshape(-1, 3))
        share = np.bincount(idx, minlength=len(COLOR_NAMES)) / len(idx)
        first, second = np.argsort(share)[::-1][:2]
        out[name] = COLOR_NAMES[first] + (f",{COLOR_NAMES[second]}" if share[second] >= 0.25 else "")
    return out
