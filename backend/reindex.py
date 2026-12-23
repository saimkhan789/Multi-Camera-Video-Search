"""Rebuild or resume the video index with a terminal progress bar."""
import argparse
import time

from tqdm import tqdm

from backend import database, detection, embedding, search_engine, video_manager


def reset_storage():
    database.DB_PATH.unlink(missing_ok=True)
    search_engine.INDEX_PATH.unlink(missing_ok=True)
    for path in database.FRAMES_DIR.glob("*.jpg"):
        path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="Delete the existing index and process every video again")
    args = parser.parse_args()

    if args.reset:
        reset_storage()
    database.init()
    search_engine.load()
    video_manager.discover()
    if not video_manager.cameras:
        parser.error("No videos found in footage/")

    print(f"Loading YOLO11n and Marqo FashionSigLIP for {len(video_manager.cameras)} cameras...", flush=True)
    detection.load()
    embedding.load()
    video_manager.start_indexing()

    try:
        with tqdm(total=1000, desc="Reindexing", bar_format="{l_bar}{bar}| {n:.0f}/{total:.0f} [{elapsed}<{remaining}]", mininterval=1) as bar:
            while True:
                status = video_manager.status()
                target = round(status["progress"] * 10)
                bar.update(target - bar.n)
                finished = sum(c["done"] for c in status["cameras"])
                bar.set_postfix(cameras=f"{finished}/{len(status['cameras'])}", frames=status["frames"], detections=status["people"])
                if status["indexing_done"] or all(c["done"] or c["error"] for c in status["cameras"]):
                    break
                time.sleep(1)
        errors = {c.name: c.error for c in video_manager.cameras.values() if c.error}
        if errors:
            for camera, error in errors.items():
                print(f"{camera}: {error}")
            raise SystemExit(1)
        print(f"Indexing complete: {status['frames']} frames, {status['people']} person detections.", flush=True)
    except KeyboardInterrupt:
        print("\nStopping; progress will be saved. Run without --reset to resume.", flush=True)
    finally:
        video_manager.shutdown()


if __name__ == "__main__":
    main()
