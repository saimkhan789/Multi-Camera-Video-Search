# Multi-Camera Video Search

**A Parallel and Distributed Computing (PDC) course project focused on concurrent multi-camera processing, synchronized shared resources, and responsive search.**

The project uses a surveillance workload to demonstrate PDC concepts: each pre-recorded video is an independent camera task, multiple tasks are indexed concurrently, and users can search shared data while background processing continues. Person detection and appearance embeddings provide a realistic compute-intensive workload for studying parallelism, synchronization, throughput, and scalability.

An operator can watch all camera feeds, type a description such as **“person wearing a red shirt and black pants”**, and review matching frames without manually scrubbing through every video.

## Application overview

- Decomposes multi-video indexing into independent, concurrent camera tasks.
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

## Parallel and Distributed Computing design

### Why this workload benefits from parallelism

Videos from different cameras can be decoded and analyzed independently. A sequential system finishes one complete video before starting the next, while this project assigns all cameras to concurrent workers. The goal is to reduce total indexing time and keep the dashboard responsive during compute-intensive processing.

The implementation uses shared-memory multithreading on one machine. Camera work can overlap during video decoding, image processing, disk access, model inference, and index updates, subject to the synchronization points below.

### Camera-level task parallelism

At startup, the backend creates one daemon indexing thread per camera and one boot thread for model loading. With **N cameras**, the application explicitly creates **N camera workers + 1 boot thread**. FastAPI request handling and native libraries may create additional threads.

```text
Boot thread ── loads shared detection and embedding models

Camera 01 worker ── decode → detect → embed → colours → store ─┐
Camera 02 worker ── decode → detect → embed → colours → store ─┼─ shared FAISS + SQLite
Camera N worker  ── decode → detect → embed → colours → store ─┘

FastAPI requests ── camera feeds, progress, and search ─────────┘
```

Each worker advances through its own video and maintains its own timestamp, sampled-frame count, detection count, completion state, and error state. A failure in one camera worker is recorded without stopping the other camera tasks.

### Concurrent indexing and search

Indexing runs in the background instead of blocking API requests. While camera workers add new vectors and metadata, the frontend can request feeds and status updates, and a user can search the portion of the index that is already available. This demonstrates task parallelism between computational workers and request-serving work.

### Synchronization and shared-state consistency

Camera workers share models and storage, so the backend uses locks to prevent unsafe concurrent access and inconsistent checkpoints.

| Shared resource | Protection | Purpose |
| --- | --- | --- |
| YOLO11n model | Detection model lock in `backend/detection.py` | Allows one detection inference at a time |
| FashionSigLIP model | Embedding lock in `backend/embedding.py` | Serializes image and text embedding calls |
| SQLite connection | Database lock in `backend/database.py` | Protects metadata reads, writes, and progress updates |
| FAISS index | Index lock in `backend/search_engine.py` | Protects vector addition, saving, and search |
| Combined storage and progress state | `_store_lock` in `backend/video_manager.py` | Keeps result storage, progress advancement, and checkpoints mutually consistent |

Approximately every 15 seconds, a checkpoint saves the FAISS index and each camera's last processed timestamp. Startup can then resume after the saved position and remove metadata whose vectors are absent from the saved index.

### Batching, vectorization, and hardware acceleration

- Person crops from the same sampled frame are combined into one embedding batch, reducing model-call overhead.
- NumPy and OpenCV perform colour analysis and array operations through optimized native routines.
- FAISS evaluates vector similarity through optimized index operations instead of Python-level pairwise loops.
- PyTorch selects CUDA automatically when a supported GPU is available, allowing GPU acceleration of detection and embedding workloads.
- Video I/O and native OpenCV, PyTorch, NumPy, and FAISS operations can overlap with other threads. Useful concurrency is therefore available despite Python's Global Interpreter Lock.

### Performance limits and Amdahl's law

Adding a thread for every camera does not guarantee linear speedup. Detection and embedding calls are serialized by model locks, and every worker shares the same CPU or GPU, memory bandwidth, disk, database, and FAISS index. These serial and contended portions limit the benefit predicted by Amdahl's law.

For a PDC performance evaluation:

1. Measure a sequential baseline and the concurrent implementation using identical videos and settings.
2. Repeat the experiment with different camera counts while keeping the hardware constant.
3. Record total wall-clock time, processed frames per second, detections per second, search latency, CPU/GPU utilization, and disk activity.
4. Repeat runs and report averages to reduce the effect of caching and background load.
5. Calculate **speedup = sequential time / concurrent time** and **parallel efficiency = speedup / number of workers**.
6. Analyze how model-lock contention and shared storage limit scalability as camera count increases.

## Distributed scaling for security-room operations

The current single-machine design demonstrates shared-memory task parallelism and the main investigation workflow. A larger deployment can evolve into a distributed platform for live monitoring, incident investigation, and evidence review.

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

### 2. Distribute video processing and inference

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

