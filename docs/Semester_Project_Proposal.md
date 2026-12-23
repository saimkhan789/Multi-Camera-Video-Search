# Multi-Camera Video Search Using Parallel and Distributed Computing

**A Local Surveillance Simulation for Text-Based Person Retrieval**  
**Semester Project Proposal — Parallel and Distributed Computing**

**Submitted by:** [Student Name]  
**Registration number:** [Registration Number]  
**Course:** [Course Code and Title]  
**Supervisor:** [Supervisor Name]  
**Department:** [Department Name]  
**Semester:** [Semester and Year]

## Abstract

Reviewing several surveillance videos manually is slow, especially when a person must be located using a description such as “person in a red shirt and black pants.” This project proposes a local multi-camera video search system that detects people, converts their appearance into searchable vectors, and returns matching camera, timestamp, frame, and bounding box information.

The main computing challenge is that video decoding, person detection, image embedding, storage, and search create a substantial workload across multiple videos. The system addresses this challenge through one indexing thread per camera, background model loading, batched image embeddings, synchronized access to shared models and storage, optional CUDA GPU acceleration, and FAISS vector search. A React browser interface and FastAPI backend form a simple client-server architecture. The semester work will evaluate indexing time, throughput, search latency, speedup, and scalability as the number of cameras increases.

**Keywords:** multithreading, GPU computing, video analytics, YOLO, FashionSigLIP, FAISS, FastAPI, surveillance search.

## Project at a Glance

- **Duration:** One semester (14 weeks)
- **Implementation type:** Working local prototype with performance evaluation and refinement
- **Input:** Multiple prerecorded videos, each representing one camera
- **Output:** Ranked person matches with visual evidence and location in the footage
- **Primary PDC techniques:** Task parallelism, multithreading, concurrent background work, GPU acceleration, batched processing, and parallel-friendly vector search

<!-- PAGE BREAK -->

# 1. Problem Statement and Objectives

## 1.1 Real-world problem

A security operator may need to find a person across recordings from several cameras. Manually watching every video is time-consuming and easy to delay when the footage is long. A useful system should allow a natural-language description and quickly identify where matching people appear.

Processing each camera sequentially creates another problem: total indexing time grows rapidly with the number and length of videos. AI inference also makes the workload computationally expensive. Parallel and Distributed Computing provides practical techniques to reduce waiting time, use hardware more effectively, and keep the user interface responsive while indexing continues.

## 1.2 Proposed solution

The proposed system treats each video file as a camera. It samples frames, detects people using YOLO11n, extracts visual embeddings from person crops using Marqo FashionSigLIP, and stores the embeddings in FAISS. Camera, timestamp, bounding box, and clothing-colour metadata are stored in SQLite. During search, the text query is converted into an embedding and compared with the stored person embeddings. Matching results are displayed in a browser with their camera, time, frame, and person box.

## 1.3 Objectives

1. Develop a working multi-camera dashboard for playing local camera simulations and searching people through text.
2. Index independent camera videos concurrently using a dedicated worker thread for each camera.
3. Keep video playback and search available while background indexing is in progress.
4. Reduce AI processing cost through frame sampling and batched person-image embeddings.
5. Use CUDA automatically when a compatible GPU is available, with CPU execution as a fallback.
6. Provide efficient similarity search using normalized vectors and FAISS.
7. Measure the performance effect of concurrency, camera count, and hardware configuration.
8. Implement safe shared-resource access and recoverable indexing through locks and checkpoints.

## 1.4 Performance questions

- How much indexing time is saved by concurrent camera processing compared with a sequential baseline?
- How do indexing throughput and search response time change as cameras are added?
- What speedup does a supported GPU provide for detection and embedding?
- Where do model locks, storage operations, and shared hardware limit further speedup?

<!-- PAGE BREAK -->

# 2. Scope and System Design

## 2.1 Semester scope

The project will support prerecorded MP4/H.264 or WebM videos as looping camera feeds, person-only detection, natural-language appearance search, clothing-colour filtering, ranked results, progress reporting, and resume after interruption. It will run locally and use permitted test footage. Person retrieval will be based on visual appearance and clothing; it will not perform face recognition or determine a person’s legal identity.

Multi-camera concurrency, CPU/GPU execution, performance benchmarking, and fault recovery are core deliverables. Live network camera ingestion, multi-machine clustering, and continuous person tracking are possible extensions after the semester objectives are complete.

## 2.2 Main components

| Component | Responsibility |
|---|---|
| React dashboard | Displays camera feeds, indexing status, search box, and visual results |
| FastAPI backend | Serves videos and frames, exposes status/search APIs, and starts background work |
| Video manager | Discovers videos and creates one indexing thread per camera |
| Frame processor | Samples one frame per second and provides timestamps |
| YOLO11n detector | Finds person boxes using confidence 0.4 and a minimum box size of 24 pixels |
| FashionSigLIP embedder | Produces 768-dimensional normalized image and text vectors |
| Colour analyzer | Estimates dominant head, upper-body, and lower-body colours using OpenCV |
| FAISS index | Stores person vectors and performs cosine-similarity search |
| SQLite database | Stores detection metadata, vector IDs, and per-camera progress |

## 2.3 Processing workflow

**Videos → concurrent camera workers → frame sampling → person detection → person crops → batched embeddings and colour extraction → FAISS + SQLite + saved frames**

For a query, the backend converts the text into a vector, searches FAISS, applies the similarity threshold and any clothing-colour filters, retrieves metadata, removes duplicate views, and returns the top 20 results. Search uses the existing index and does not process the videos again.

## 2.4 Expected user interaction

1. The user places videos in the `footage/` folder and starts the system.
2. Camera feeds appear while AI models load and indexing begins in the background.
3. The user enters a query such as “person wearing a red shirt and black pants.”
4. The dashboard displays ranked frames with person boxes, camera names, timestamps, similarity scores, and detected colours.

<!-- PAGE BREAK -->

# 3. Parallel and Distributed Computing Design

## 3.1 Task parallelism through multithreading

Each camera is an independent indexing task. `video_manager.py` starts a thread named `index-<camera>` for every video. While one worker decodes a frame, another can perform colour analysis, prepare crops, write a frame, or wait for storage. This overlaps suitable stages across cameras instead of completing one entire video before starting the next.

A separate `boot` thread loads YOLO and FashionSigLIP and starts the camera workers. The web application can therefore open and serve requests during model initialization. FastAPI/Uvicorn also manages request handling separately from these application-created workers.

## 3.2 Synchronization and shared resources

The camera threads share AI models, SQLite, FAISS, and progress state. Locks protect these resources:

- **Detection lock:** permits one YOLO inference at a time.
- **Embedding lock:** serializes image and text embedding calls on the shared model.
- **Database lock:** protects the shared SQLite connection and transactions.
- **FAISS lock:** protects index addition, saving, and search.
- **Storage/progress lock:** keeps detection storage, vector insertion, and progress updates consistent during checkpoints.

These locks prevent unsafe concurrent access and data races. They also serialize model inference, so their effect will be included in performance analysis rather than assuming linear speedup.

## 3.3 GPU and data-level parallelism

YOLO detection and FashionSigLIP embedding select CUDA when PyTorch reports a compatible GPU; otherwise they run on CPU. Deep-learning inference performs many tensor operations in parallel on the selected device. Person crops from the same sampled frame are embedded together as a batch, improving efficiency compared with separate model calls for every crop.

NumPy and OpenCV provide vectorized image/colour operations. FAISS compares the query vector with many stored vectors using optimized inner-product search. Because vectors are L2-normalized, inner product gives cosine similarity.

## 3.4 Client-server distribution and scalability

The React client and FastAPI server communicate through HTTP APIs. This separates presentation from computation and allows the server to be moved to a more powerful machine while users retain browser access. The semester deployment is local; the same interface provides a straightforward base for future worker processes or multi-node deployment.

## 3.5 Efficiency and reliability

Sampling at one frame per second reduces redundant processing. Checkpoints save FAISS and per-camera progress every 15 seconds, allowing interrupted indexing to resume. A camera error is recorded without immediately stopping other camera workers.

<!-- PAGE BREAK -->

# 4. Implementation and Evaluation Methodology

## 4.1 Implementation approach

1. Prepare a representative set of permitted videos with different lengths, resolutions, numbers of people, and camera counts.
2. Configure the FastAPI backend, React frontend, YOLO11n, FashionSigLIP, FAISS, and SQLite.
3. Verify sequential correctness of detection, embedding, metadata storage, and text search.
4. Run concurrent camera workers and verify lock-protected model and storage access.
5. Test background search during indexing, checkpoint saving, restart, and resume.
6. Add repeatable benchmark scripts or measurements for sequential and concurrent execution.
7. Tune only documented parameters, including sample rate, detection confidence, and similarity threshold.

## 4.2 Experimental design

Experiments will use the same videos, sample rate, model settings, and hardware for fair comparisons. Each configuration will run three times after a warm-up run, and the mean will be reported. Tests will use 1, 2, 4, and 8 camera tasks where suitable footage is available.

**Configurations**

- Sequential camera indexing as the baseline
- Concurrent indexing with one worker per camera
- CPU-only execution
- CUDA execution, if compatible hardware is available
- Search during completed indexing and search while background indexing is active

## 4.3 Metrics

- **Total indexing time:** time from worker start until all cameras finish
- **Throughput:** sampled frames or person detections processed per second
- **Speedup:** `Speedup = Sequential time / Concurrent time`
- **Efficiency:** `Efficiency = Speedup / Number of camera workers`
- **Search latency:** time from query submission to returned results
- **Resource use:** CPU, GPU, and memory observations where tools permit
- **Scalability:** changes in time and throughput as camera count increases
- **Result quality:** manual inspection of a small labelled query set using relevant matches found and obvious false matches

## 4.4 Success criteria

The project will be considered successful if it completes multi-camera indexing and search correctly, remains responsive during background work, resumes after interruption, and demonstrates measurable indexing-time improvement over the sequential baseline on the test machine. All reported values will come from experiments; no fixed speedup is assumed in advance.

## 4.5 Risks and mitigation

| Risk | Mitigation |
|---|---|
| Shared models limit concurrency | Measure lock waiting and use batching; avoid unsafe parallel model calls |
| Many cameras exhaust memory | Limit test size and propose bounded worker/process pools for scaling |
| Weak matches in difficult lighting | Use confidence/similarity thresholds and report qualitative limitations |
| Interrupted indexing loses work | Save checkpoints and test resume behaviour |
| Large first-run model download | Cache models and prepare them before demonstrations |

<!-- PAGE BREAK -->

# 5. Work Plan, Resources, and Deliverables

## 5.1 Fourteen-week schedule

| Weeks | Planned work |
|---|---|
| 1–2 | Finalize requirements, collect permitted footage, and study PDC and model components |
| 3–4 | Verify video ingestion, frame sampling, person detection, and metadata design |
| 5–6 | Verify image/text embeddings, FAISS indexing, colour filtering, and search |
| 7 | Complete dashboard integration and conduct interim review |
| 8–9 | Validate camera threads, background startup, locks, and concurrent search |
| 10 | Test checkpoints, failure handling, restart, and resume |
| 11–12 | Run sequential/concurrent, camera-scaling, and CPU/GPU experiments |
| 13 | Analyze results, refine bottlenecks, and prepare the demonstration |
| 14 | Complete report, presentation, source-code review, and final submission |

## 5.2 Hardware and software resources

- A development computer with Python 3.11/3.12 and Node.js 18 or later
- Optional CUDA-compatible GPU; CPU-only execution remains supported
- FastAPI, Uvicorn, OpenCV, PyTorch, Ultralytics YOLO11n, Open Clip, Transformers, NumPy, FAISS, and SQLite
- React with Vite for the browser dashboard
- Locally stored, permitted surveillance-style videos and a small manually checked query set

## 5.3 Deliverables

1. Working multi-camera video search prototype with source code
2. Browser dashboard with camera feeds, indexing status, and ranked visual results
3. Concurrent indexing with synchronization, GPU selection, and recoverable progress
4. Benchmark results for time, throughput, speedup, search latency, and scalability
5. Final report, architecture/workflow diagrams, demonstration, and presentation

## 5.4 Ethical and practical considerations

Only owned, public, or permission-granted footage will be used. Videos and generated metadata will remain local during the semester demonstration. The system retrieves appearance matches and should be treated as decision support; a user must review visual matches before drawing conclusions.

## 5.5 Conclusion

This project applies PDC techniques to a clear real-world problem: finding people efficiently across multiple video sources. Its scope is suitable for one semester because it combines a focused working application with measurable experiments in multithreading, concurrent background processing, GPU computing, batched inference, vector search, synchronization, and scalability. The final evaluation will show both the performance gains and the practical limits of concurrent video analytics.

<!-- PAGE BREAK -->

# 6. References and Implementation Notes

## 6.1 Core technologies

- **Ultralytics YOLO11n:** compact object detection model used for person detection
- **Marqo FashionSigLIP:** vision-language model used for image and text embeddings
- **FAISS:** library for efficient similarity search over dense vectors
- **PyTorch:** tensor computation and CPU/CUDA model execution
- **OpenCV and NumPy:** video decoding, image operations, and vectorized colour analysis
- **FastAPI and React:** HTTP backend and browser-based user interface
- **SQLite:** persistent detection metadata and camera checkpoints

## 6.2 Important implementation parameters

| Parameter | Current value |
|---|---|
| Frame sampling rate | 1 frame per second |
| Person class | YOLO class 0 |
| Person confidence threshold | 0.4 |
| Minimum accepted person box | 24 × 24 pixels |
| Embedding dimension | 768 |
| Similarity measure | Cosine similarity through inner product of normalized vectors |
| General similarity threshold | 0.25 |
| Maximum returned results | 20 |
| Candidates for general search | Up to 500 |
| Checkpoint interval | 15 seconds |

## 6.3 Proposal boundary

The proposal focuses on evaluating and refining the existing local prototype. Sequential benchmarking and CPU/GPU comparisons are planned semester experiments. Multi-process worker pools, live camera streaming, person tracking, and multi-machine execution are extensions beyond the required semester deliverables.
