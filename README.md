# Multi-Camera Video Search

A local surveillance simulation that turns pre-recorded videos into a multi-camera monitoring dashboard and makes the people in those videos searchable with natural language.

An operator can watch all camera feeds, type a description such as **“person wearing a red shirt and black pants”**, and review matching frames without manually scrubbing through every video.

## What the project does

- Displays every video in `footage/` as a named, looping camera feed.
- Samples each video at one frame per second and processes cameras concurrently.
- Detects people with YOLO11n and saves their bounding boxes.
- Converts person crops into appearance embeddings using Marqo FashionSigLIP.
- Estimates head, upper-body, and lower-body clothing colours with OpenCV.
- Stores embeddings in FAISS and detection metadata in SQLite.
- Searches the existing index with plain-text descriptions while indexing continues.
- Saves checkpoints so interrupted indexing can resume after a restart.

Each search result includes the camera name, video timestamp, saved frame, bounding box, similarity score, estimated clothing colours, and other cameras containing a duplicate view. Search is based on visual appearance and clothing attributes, with the operator reviewing the returned evidence.

## How it works

```text
Video files
   ↓
OpenCV frame sampling
   ↓
YOLO11n person detection
   ↓
FashionSigLIP appearance embeddings + clothing colour extraction
   ↓
FAISS vector index + SQLite metadata + JPEG evidence frames
   ↓
Natural-language search through the React dashboard
```

The FastAPI backend serves camera feeds, indexing status, saved frames, and search results. The React frontend provides the camera grid, search box, progress display, and visual result cards.

| Component | Role |
| --- | --- |
| React + Vite | Monitoring and search dashboard |
| FastAPI | Camera, status, frame, and search API |
| OpenCV | Video decoding and clothing colour analysis |
| YOLO11n | Person detection |
| FashionSigLIP | Image and text embeddings for appearance search |
| FAISS | Fast similarity search over person embeddings |
| SQLite | Detection metadata and indexing checkpoints |

## Scaling for security-room operations

The current single-machine design demonstrates the main investigation workflow. A larger deployment can evolve into a centralized platform for live monitoring, incident investigation, and evidence review.

### Target production architecture

```text
IP cameras (RTSP/ONVIF)
   ↓
Stream ingestion and camera registry
   ↓
Distributed job queue
   ↓
GPU detection and embedding workers
   ↓
PostgreSQL + vector database + object storage
   ↓
Search and alert APIs
   ↓
Security-room dashboard, case review, and evidence export
```

### 1. Connect live camera infrastructure

Replace file-based camera discovery with RTSP/ONVIF stream ingestion using a video gateway such as FFmpeg or GStreamer. Add a camera registry for locations, zones, stream addresses, and health state. Use UTC timestamps, synchronized camera clocks, automatic reconnection, and configurable recording retention so operators can move between live view and playback.

### 2. Distribute video and AI processing

Move camera jobs into a queue and use bounded worker pools instead of allowing an unlimited number of processing threads. Separate video decoding, person detection, and embedding generation into independently scalable services. GPU inference workers can process camera partitions in parallel, while queue limits and backpressure protect the system during busy periods or reconnect storms.

### 3. Introduce shared production storage

Use PostgreSQL for camera, detection, incident, and audit metadata; a production vector service for similarity search; and object storage for snapshots and evidence clips. Partition or index records by site, camera, and time to keep investigations fast as retention grows. Apply lifecycle rules to control storage costs and meet retention policies.

### 4. Build an operator-centred workflow

Extend the dashboard with camera and time filters, floor-plan or zone views, playback synchronized across cameras, saved investigations, and case-based evidence export. Additional analytics can support restricted-zone intrusion, loitering, or crowd alerts for operator review. Search results can become a starting point for reviewing nearby footage and documenting an incident.

### 5. Add reliability and observability

Monitor stream uptime, frame-processing rate, dropped frames, queue depth, indexing lag, search latency, GPU utilization, and storage capacity. Health checks, redundant ingestion services, worker restart policies, replicated databases, and regular backups help keep the security room operational during component failures.

### 6. Protect access and evidence

Integrate single sign-on and role-based access control for operators, supervisors, and administrators. Protect streams and APIs with TLS, encrypt stored evidence, maintain audit logs for searches and exports, and apply documented privacy and retention policies. Site-specific evaluation should measure detection quality, search accuracy, alert precision, and end-to-end latency under realistic lighting and crowd conditions.

These changes support faster investigations, centralized multi-site monitoring, controlled evidence handling, and better visibility into the health of the camera network.

## Requirements

- Python 3.11 or 3.12; Python 3.12 is recommended.
- Node.js 18 or newer.
- Sufficient disk space for saved JPEG frames and the FAISS index.
- Internet access for dependency installation and any model weights that are not already cached. FashionSigLIP is approximately 800 MB.
- MP4 (H.264) or WebM videos for browser playback. Other OpenCV-supported formats may be indexed but might not play in the dashboard.

The application runs on CPU and automatically uses CUDA when PyTorch detects a supported GPU.

## Installation

### Windows PowerShell

Run from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
cd frontend
npm ci
cd ..
```

If PowerShell blocks environment activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.

### Linux or macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cd frontend
npm ci
cd ..
```

## Run the project

1. Add videos to `footage/`, for example `camera_01.mp4` and `camera_02.mp4`. The filename without its extension becomes the camera name.
2. From the project root, start the frontend and backend together:

   ```bash
   npm run dev --prefix frontend
   ```

   This starts FastAPI on `127.0.0.1:8000` and Vite on `127.0.0.1:5173`.

3. Open [http://localhost:5173](http://localhost:5173). The configured Vite server also opens it automatically.
4. Wait for **Loading AI models…** to clear. The status bar then shows indexing progress. Search becomes available after the models load and uses whatever has already been indexed.
5. Enter a query such as:

   ```text
   person wearing a red shirt and black pants
   ```

Press **Ctrl+C** in the terminal running the development command to stop both servers. Restart the backend after adding or removing videos.

## Rebuild or resume the index

Stop the backend first. From the project root on Windows, rebuild everything with:

```powershell
.\.venv\Scripts\python.exe -m backend.reindex --reset
```

On Linux or macOS:

```bash
./.venv/bin/python -m backend.reindex --reset
```

`--reset` deletes the existing SQLite metadata, FAISS index, and saved frames before processing every video again. Omit it to resume an interrupted run. The terminal displays progress, elapsed time, estimated remaining time, processed frames, and person detections.

Use a reset after replacing videos, changing the embedding model, or modifying detection or colour-analysis settings.

## Configuration

- `backend/frame_processor.py`: `SAMPLE_FPS` controls frame sampling; the default is one frame per second.
- `backend/detection.py`: `CONFIDENCE` controls person-detection confidence, and `_classify` contains colour limits.
- `backend/search_engine.py`: `SIMILARITY_THRESHOLD` defaults to `0.08`, `TOP_K` defaults to `20`, and `CANDIDATES` defaults to `500`.
- `backend/search_engine.py`: `UPPER_WORDS`, `LOWER_WORDS`, and `HEAD_WORDS` define garment terms used by colour-and-clothing queries.

Raise the similarity threshold for fewer, stricter matches or lower it for broader results. Lighting, occlusion, small subjects, and similar clothing can affect detection and ranking, so thresholds should be validated with representative footage.

## Project layout

```text
backend/             FastAPI, video processing, detection, embeddings, and search
frontend/            React dashboard and combined development launcher
footage/             Input videos used as simulated camera feeds
storage/frames/      Saved evidence frames
storage/faiss.index  Person appearance vectors
storage/metadata.db  Detection metadata and indexing progress
```
