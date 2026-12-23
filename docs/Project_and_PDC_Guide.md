# Multi-Camera Video Search
## Simple Project and PDC Explanation Guide

**Project:** Local Surveillance Simulation  
**Purpose:** Find people in multiple videos using a text description

## 1. What does the project do?

The system turns every video in the `footage/` folder into a simulated camera. A browser dashboard plays the videos as looping feeds. In the background, the backend examines sampled frames, detects people, and builds a searchable index of their appearance.

A user can type a description such as **“person wearing a red shirt and black pants.”** The system returns up to 20 matching person detections. Each result shows:

- The camera name and video timestamp
- The saved frame with a box around the person
- A similarity score
- Estimated head, upper-body, and lower-body colours
- Other cameras containing a duplicate view, when detected

The main benefit is that the user searches an index instead of manually watching every video or running AI again for each query.

## 2. What problem does it solve?

Manually reviewing several videos is slow. Processing every frame with AI is also expensive. This project reduces both efforts by sampling frames, detecting only people, indexing their visual features once, and processing independent cameras concurrently.

## 3. What are the main parts?

| Part | Simple role |
|---|---|
| React dashboard | Camera grid, search box, progress display, and result cards |
| FastAPI backend | Connects the browser to videos, status, and search functions |
| OpenCV | Reads video frames and analyzes clothing colours |
| YOLO11n | Detects people and returns bounding boxes |
| FashionSigLIP | Converts person images and text queries into comparable vectors |
| FAISS | Finds image vectors similar to the query vector |
| SQLite | Stores camera, timestamp, box, colour, and progress information |
| `storage/frames/` | Stores frames used to display search evidence |

## 4. What is the input and output?

**Input:** Local video files plus a natural-language query.  
**Output:** Ranked person matches with camera, time, frame, bounding box, score, and colour information.

The current system retrieves people by appearance. It does not identify faces or confirm who a person is.

<!-- PAGE BREAK -->

# 5. How does the project work?

## A. Startup and camera discovery

1. FastAPI initializes SQLite, loads or creates the FAISS index, and discovers video files.
2. A background thread named `boot` loads YOLO11n and FashionSigLIP.
3. The dashboard can open while the models are loading.
4. The backend starts one indexing worker for each camera.
5. The browser requests the camera list and asks for indexing status every two seconds.

## B. Indexing each camera

For every sampled frame, the camera worker performs these steps:

1. **Sample:** OpenCV selects one frame per second and assigns its video timestamp.
2. **Detect:** YOLO11n looks only for the person class. The confidence threshold is 0.4, and boxes smaller than 24 pixels are ignored.
3. **Crop:** Each person box is cropped from the full frame.
4. **Embed:** All person crops in that frame are sent as one batch to FashionSigLIP. Each crop becomes a 768-dimensional vector.
5. **Analyze colour:** OpenCV examines head, upper-body, and lower-body regions and records dominant colours.
6. **Save evidence:** If people are found, the sampled frame is saved as a JPEG.
7. **Store metadata:** SQLite receives one row per person. Its row ID is also used as the FAISS vector ID.
8. **Index vectors:** FAISS stores the normalized vectors for similarity search.
9. **Update progress:** The worker advances the camera timestamp and counters.
10. **Checkpoint:** Approximately every 15 seconds, FAISS and camera progress are saved so indexing can resume.

If one camera fails, its error is recorded and the other workers can continue. Search can use the portion of the index that is already available.

## C. Searching

1. The query is prepared as “a photo of …” and FashionSigLIP converts it into a normalized text vector.
2. FAISS compares this vector with stored person vectors. Normalized inner product gives cosine similarity.
3. A general query keeps scores of at least 0.25 and examines up to 500 candidates.
4. Colour-plus-garment queries, such as “red shirt,” also filter the relevant measured body region.
5. SQLite supplies the matching camera, timestamp, frame, box, and colour metadata.
6. Duplicate views are grouped, and the best 20 results are returned.

**Simple pipeline:**  
`Videos → camera threads → sampled frames → YOLO → person vectors + colours → FAISS + SQLite → text search → visual results`

<!-- PAGE BREAK -->

# 6. Parallel and Distributed Computing Concepts

## 6.1 Multithreading and task parallelism

Each camera is an independent task, so the backend creates a thread named `index-<camera>` for it. With **N cameras**, the application explicitly creates **N camera threads + 1 boot thread**. For example, four cameras create five named application threads. Uvicorn/FastAPI request workers and native libraries may use additional threads, so the process-wide total is not fixed.

Camera work can overlap: one worker may decode video while another analyzes colours or writes data. The dashboard remains responsive because indexing runs in the background.

## 6.2 Why are locks used?

The threads share models and storage. Locks allow only the permitted operation at one time and prevent inconsistent updates.

| Lock/resource | What it protects |
|---|---|
| Detection model lock | Allows one YOLO inference at a time |
| Embedding model lock | Allows one image or text embedding call at a time |
| SQLite lock | Protects shared database reads and writes |
| FAISS lock | Protects vector addition, saving, and search |
| Storage/progress lock | Keeps metadata, vectors, and checkpoint progress consistent |

The model locks make shared inference safe but limit speedup. Frame decoding and other work outside these locks can still overlap. A checkpoint holds the storage/progress lock while saving related state.

## 6.3 GPU computing

Detection and embedding choose **CUDA** when PyTorch detects a supported GPU; otherwise they use the CPU. GPUs accelerate the large tensor operations inside the neural networks. CUDA use is automatic, and no separate GPU algorithm was written for this project.

## 6.4 Other performance techniques

- **Frame sampling:** One frame per second avoids processing every video frame.
- **Batched inference:** Person crops from a frame share one embedding call.
- **Vectorized operations:** NumPy/OpenCV process arrays efficiently.
- **FAISS similarity search:** Optimized vector comparisons avoid comparing embeddings through slow Python loops.
- **Client-server design:** React and FastAPI communicate through HTTP, separating interface work from backend computation. The semester system runs both sides locally.
- **Concurrent search:** Queries use the existing index while indexing continues, subject to the FAISS and model locks.

The current implementation uses threads rather than Python multiprocessing. Multi-process workers and multi-machine execution are future scaling options.

## 6.5 Amdahl’s law in simple terms

Only work that overlaps can benefit from camera-level concurrency. Model inference is serialized by locks, and all workers share the same CPU/GPU, disk, and memory. Therefore, adding cameras will not produce unlimited or perfectly linear speedup. Benchmarks are needed to measure the actual gain.

<!-- PAGE BREAK -->

# 7. Likely Questions and Short Answers

**Why use two AI models?**  
YOLO answers “where is a person?” FashionSigLIP answers “how well does this person image match this text?”

**Why use both FAISS and SQLite?**  
FAISS is optimized for vector similarity. SQLite stores descriptive metadata and resume progress. The shared ID connects each vector to its metadata.

**Why does the system sample one frame per second?**  
It greatly reduces computation while still giving one-second search granularity. A higher rate may find brief appearances but costs more time and storage.

**How many threads does four-camera indexing use?**  
Four camera workers plus one boot thread are explicitly created. Server and native-library threads are additional and managed externally.

**Do all camera stages run simultaneously?**  
Independent work can overlap. YOLO calls share one detection lock, FashionSigLIP calls share one embedding lock, and shared storage/index operations use their own locks.

**Does Python’s GIL make the threads useless?**  
No. The workload includes video I/O and native OpenCV, PyTorch, YOLO, FAISS, and GPU operations, so useful work can overlap. Pure Python CPU-bound sections would receive less benefit; multiprocessing is a possible later improvement.

**How does the system resume indexing?**  
Checkpoints save the FAISS index and each camera’s last processed timestamp every 15 seconds and during shutdown. On restart, workers continue after the saved timestamp. Startup also removes metadata rows whose vectors are absent from the saved index.

**Can a user search before indexing finishes?**  
Yes, after the models are ready. Results come from whatever has already been indexed.

**Why might a result be wrong?**  
Lighting, occlusion, small people, similar clothing, and model limitations can affect detection and similarity. A red cap query may also match other red clothing. Thresholds improve strictness but cannot guarantee perfect retrieval.

**How is performance evaluated?**  
Compare sequential and concurrent indexing using identical videos and settings. Record total time, frames/second, detections/second, search latency, and resource use. Repeat runs, vary camera count, and calculate `speedup = sequential time / concurrent time`.

**How can it scale later?**  
Use a bounded worker or process pool, distribute camera jobs across machines, place models on GPU servers, and replace local storage with shared services when required.

## 8. Two-Minute Demonstration

1. Show several looping camera feeds and the indexing progress bar.
2. Explain that one worker indexes each camera in the background.
3. Search “person wearing a red shirt and black pants.”
4. Point out the returned camera, timestamp, box, score, and colours.
5. Explain that YOLO found the person, FashionSigLIP created the vectors, FAISS searched them, and SQLite supplied the details.
6. Conclude with the PDC idea: concurrent camera tasks, background processing, synchronization, batching, optional GPU execution, and fast vector search.

## 9. Quick Run Summary

From the project root, start the backend with `uvicorn backend.main:app --reload`. From `frontend/`, start Vite with `npm run dev`, then open `http://localhost:5173`. Place videos in `footage/` before backend startup. Full setup and reindex commands are in the project `README.md`.
