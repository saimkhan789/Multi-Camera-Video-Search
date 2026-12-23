# Video Intelligence (Local Surveillance Simulation)

Drop videos into `footage/`; each becomes a looping "live camera" in a browser dashboard. AI indexes the people in the footage in the background, and you search them with plain text ("man wearing a red cap").

Stack: FastAPI, OpenCV, YOLO11n, Marqo FashionSigLIP, FAISS, SQLite, React (Vite). Runs on CPU; uses CUDA automatically if available.

## Requirements

- **Python 3.11 or 3.12** (3.12 recommended; newer versions may lack wheels for torch/faiss)
- **Node.js 18+**
- Internet on the first run only: YOLO weights (~5 MB, saved as `yolo11n.pt` in the project root) and FashionSigLIP weights (~800 MB, cached by Hugging Face) are downloaded automatically.
- Videos must be browser-playable, i.e. **MP4 (H.264)** or WebM. Other formats may be indexed but will not play in the dashboard.

## Install (once)

From the project root, in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

(If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)

## Run

1. Put your videos in `footage/` (e.g. `camera_01.mp4`, `camera_02.mp4`). The file name is the camera name.
2. **Run both servers** (one terminal):

   ```powershell
   cd frontend
   npm run dev
   ```

3. Open http://localhost:5173 (it opens automatically). Press **Ctrl+C** in that terminal to stop both the frontend and backend.

The feeds play immediately. The status line shows "Loading AI models…" and then "Indexing: N%". Search works on whatever has been indexed so far; searching never re-processes the videos.

## Tuning

- `backend/search_engine.py`: `SIMILARITY_THRESHOLD` (default 0.08) and `TOP_K` (default 20). Raise the threshold for fewer, stricter results; lower it for more. FashionSigLIP scores are lower than the previous CLIP model's scores.
- `backend/search_engine.py`: colour + garment queries ("red shirt", "black pants") filter on the measured clothing colour. Add garment names to `UPPER_WORDS`, `LOWER_WORDS` or `HEAD_WORDS`.
- `backend/detection.py`: the colour limits are in `_classify`. After changing them, clear `storage/` and re-index.
- `backend/frame_processor.py`: `SAMPLE_FPS` (default 1 frame per second).
- `backend/detection.py`: `CONFIDENCE` for person detection.

## Reindex with a progress bar

Stop the backend first, then run this from the project root:

```powershell
.\.venv\Scripts\python.exe -m backend.reindex --reset
```

The bar shows overall progress, elapsed time, estimated time remaining, processed frames, and person detections. To resume an interrupted run, omit `--reset`.

## Notes

- Indexing progress is saved in `storage/`, so restarting resumes where it stopped. Use the command above to re-index from scratch after changing/replacing videos or changing the embedding model.
- Adding or removing videos requires restarting the backend.
- FashionSigLIP is not a perfect attribute detector (a red cap may match a red hoodie). Tune the threshold.
