"""FAISS index + text search. Tune the two constants below."""
import re
import threading

import faiss
import numpy as np

from backend import database, embedding

# ---- tunable settings -------------------------------------------------------
SIMILARITY_THRESHOLD = 0.08   # FashionSigLIP cosine similarity; raise for stricter, lower for more results
TOP_K = 20                    # max number of results returned
CANDIDATES = 500              # vectors fetched before threshold/de-duplication
# -----------------------------------------------------------------------------

INDEX_PATH = database.STORAGE_DIR / "faiss.index"
_index = None
_lock = threading.Lock()


def load():
    global _index
    if INDEX_PATH.exists():
        _index = faiss.read_index(str(INDEX_PATH))
    else:
        _index = faiss.IndexIDMap(faiss.IndexFlatIP(embedding.DIM))
    # keep SQLite consistent with whatever vectors were actually saved
    database.prune(faiss.vector_to_array(_index.id_map))


def add(ids, vectors):
    with _lock:
        _index.add_with_ids(np.ascontiguousarray(vectors, dtype="float32"), np.array(ids, dtype="int64"))


def save():
    with _lock:
        faiss.write_index(_index, str(INDEX_PATH))


# ---- colour words in the query ("red shirt", "black pants") --------------------
COLOR_WORDS = {"black": "black", "white": "white", "gray": "gray", "grey": "gray", "red": "red", "maroon": "red",
               "orange": "orange", "brown": "brown", "yellow": "yellow", "green": "green", "blue": "blue",
               "navy": "blue", "purple": "purple", "pink": "pink"}
UPPER_WORDS = {"shirt", "tshirt", "tee", "kurta", "kameez", "jacket", "coat", "hoodie", "sweater", "top",
               "blouse", "dress", "uniform", "vest", "abaya"}
LOWER_WORDS = {"pants", "pant", "trousers", "trouser", "jeans", "shalwar", "shorts", "skirt"}
HEAD_WORDS = {"cap", "hat", "hijab", "scarf", "helmet", "turban"}
GARMENT_REGION = {**{w: "upper" for w in UPPER_WORDS}, **{w: "lower" for w in LOWER_WORDS}, **{w: "head" for w in HEAD_WORDS}}


def parse_colors(query):
    """"man in red shirt and black pants" -> [("upper", "red"), ("lower", "black")]."""
    words = re.sub(r"t[\s-]?shirt", "tshirt", query.lower())
    words = re.findall(r"[a-z]+", words)
    found = []
    for i, w in enumerate(words):
        if w not in COLOR_WORDS:
            continue
        for nxt in words[i + 1:i + 4]:           # the garment within the next 3 words
            if nxt in GARMENT_REGION:
                found.append((GARMENT_REGION[nxt], COLOR_WORDS[w]))
                break
            if nxt in COLOR_WORDS:
                break
    return found


def search(query):
    """Return matches, best first.

    - Colour + garment words ("red shirt") filter on the measured colour of that body area;
      FashionSigLIP similarity then decides the order (threshold not applied, except for caps/hats).
    - Without a colour word, only FashionSigLIP similarity >= SIMILARITY_THRESHOLD is kept.
    The same moment seen by several cameras (same timestamp and box position) is one
    result; the other cameras are listed in "also_on".
    """
    wanted = parse_colors(query)
    # the head area is tiny and often shows the wall behind, so caps/hats must also pass the threshold
    use_threshold = not wanted or any(region == "head" for region, _ in wanted)
    prompt = query if query.lower().startswith("a photo") else f"a photo of {query}"
    qvec = embedding.embed_text(prompt)
    with _lock:
        if _index.ntotal == 0:
            return []
        k = _index.ntotal if wanted else min(CANDIDATES, _index.ntotal)
        scores, ids = _index.search(qvec, k)
    hits = [(int(i), float(s)) for i, s in zip(ids[0], scores[0])
            if i != -1 and (not use_threshold or s >= SIMILARITY_THRESHOLD)]
    rows = database.get_detections([i for i, _ in hits])
    if wanted:  # people whose main colour matches come before those where it is only the second colour
        def main_match(vid):
            r = rows.get(vid)
            return bool(r) and all((r[f"{g}_color"] or "").split(",")[0] == color for g, color in wanted)
        hits.sort(key=lambda hit: (not main_match(hit[0]), -hit[1]))
    results, seen = [], {}
    for vid, score in hits:
        r = rows.get(vid)
        if not r:
            continue
        if any(color not in (r[f"{region}_color"] or "").split(",") for region, color in wanted):
            continue
        key = (r["timestamp"], round(r["x1"] / r["frame_w"], 2), round(r["y1"] / r["frame_h"], 2),
               round(r["x2"] / r["frame_w"], 2), round(r["y2"] / r["frame_h"], 2))
        if key in seen:
            if r["camera"] != seen[key]["camera"] and r["camera"] not in seen[key]["also_on"]:
                seen[key]["also_on"].append(r["camera"])
            continue
        if len(results) >= TOP_K:
            continue
        item = {
            "camera": r["camera"],
            "also_on": [],
            "timestamp": r["timestamp"],
            "score": round(score, 4),
            "colors": {"head": r["head_color"], "upper": r["upper_color"], "lower": r["lower_color"]},
            "frame_url": f"/frames/{r['frame_path']}",
            "box": {  # normalised 0..1 so the UI can draw it at any size
                "x": r["x1"] / r["frame_w"], "y": r["y1"] / r["frame_h"],
                "w": (r["x2"] - r["x1"]) / r["frame_w"], "h": (r["y2"] - r["y1"]) / r["frame_h"],
            },
        }
        seen[key] = item
        results.append(item)
    return results
