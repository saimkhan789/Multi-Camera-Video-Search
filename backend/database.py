"""SQLite metadata. One row per detected person crop; its id doubles as the FAISS vector id."""
import sqlite3
import threading
from pathlib import Path

STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage"
FRAMES_DIR = STORAGE_DIR / "frames"
DB_PATH = STORAGE_DIR / "metadata.db"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

_lock = threading.Lock()
_conn = None


def init():
    global _conn
    _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    _conn.row_factory = sqlite3.Row
    with _lock:
        _conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,   -- = FAISS vector id
                camera TEXT NOT NULL,
                timestamp REAL NOT NULL,                -- seconds in the video
                frame_path TEXT NOT NULL,               -- file name inside storage/frames
                x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER,
                frame_w INTEGER, frame_h INTEGER,
                head_color TEXT DEFAULT '', upper_color TEXT DEFAULT '', lower_color TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS progress (
                camera TEXT PRIMARY KEY,
                last_ts REAL NOT NULL
            );
            """
        )
        cols = [r[1] for r in _conn.execute("PRAGMA table_info(detections)")]
        for c in ("head_color", "upper_color", "lower_color"):
            if c not in cols:
                _conn.execute(f"ALTER TABLE detections ADD COLUMN {c} TEXT DEFAULT ''")
        _conn.commit()


def prune(valid_ids):
    """Drop rows whose vector is not in the saved FAISS index (crash recovery)."""
    valid = set(int(i) for i in valid_ids)
    with _lock:
        rows = _conn.execute("SELECT id FROM detections").fetchall()
        stale = [(r["id"],) for r in rows if r["id"] not in valid]
        if stale:
            _conn.executemany("DELETE FROM detections WHERE id = ?", stale)
            _conn.commit()


def add_detections(camera, timestamp, frame_file, frame_w, frame_h, boxes, colors):
    """Insert one row per box; returns the new ids (same order as boxes)."""
    ids = []
    with _lock:
        for (x1, y1, x2, y2), col in zip(boxes, colors):
            cur = _conn.execute(
                "INSERT INTO detections (camera, timestamp, frame_path, x1, y1, x2, y2, frame_w, frame_h, head_color, upper_color, lower_color) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (camera, timestamp, frame_file, int(x1), int(y1), int(x2), int(y2), frame_w, frame_h,
                 col["head"], col["upper"], col["lower"]),
            )
            ids.append(cur.lastrowid)
        _conn.commit()
    return ids


def get_detections(ids):
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    with _lock:
        rows = _conn.execute(f"SELECT * FROM detections WHERE id IN ({marks})", [int(i) for i in ids]).fetchall()
    return {r["id"]: dict(r) for r in rows}


def count_people(camera):
    with _lock:
        return _conn.execute("SELECT COUNT(*) FROM detections WHERE camera = ?", (camera,)).fetchone()[0]


def get_progress(camera):
    with _lock:
        row = _conn.execute("SELECT last_ts FROM progress WHERE camera = ?", (camera,)).fetchone()
    return row["last_ts"] if row else -1.0


def set_progress(camera, last_ts):
    with _lock:
        _conn.execute("INSERT OR REPLACE INTO progress (camera, last_ts) VALUES (?, ?)", (camera, last_ts))
        _conn.commit()
