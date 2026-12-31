"""Record an 8-second webcam clip with YOLO26-pose predictions drawn on it.

Usage:  uv run python detect.py

Phase 1: no fine-tuned weights exist yet, so the generic pretrained model runs
         and the clip is saved as failed_attempt.mp4.
Phase 2: once best.pt exists, the fine-tuned model runs
         and the clip is saved as successful_attempt.mp4.
"""

import os
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

CUSTOM_WEIGHTS = Path("runs/pose/train/weights/best.pt")
BASE_WEIGHTS = "yolo26n-pose.pt"  # downloaded automatically on first run
OUTPUT_DIR = Path("runs/pose/predict")
RECORD_SECONDS = 8
VIDEO_FPS = 20


def pick_device():
    """Use a GPU if there is one, otherwise the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def record(weights, output_path):
    device = pick_device()
    print(f"Device: {device} | Model: {weights}")
    model = YOLO(weights)

    cap = cv2.VideoCapture(0)  # 0 = the default camera
    if not cap.isOpened():
        raise SystemExit("ERROR: cannot open the webcam. Close other apps using it (Zoom, Teams) and retry.")

    # The first prediction is slow, so do it before the clock starts.
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise SystemExit("ERROR: the webcam opened but returned no image. Check camera permissions.")
    model.predict(frame, imgsz=640, device=device, verbose=False)

    height, width = frame.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (width, height))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"ERROR: cannot create the video file {output_path}")

    print(f"Recording {RECORD_SECONDS} seconds - show your hand! (press 'q' to stop early)")
    frames_written = 0
    start = time.time()
    while (elapsed := time.time() - start) < RECORD_SECONDS:
        ok, frame = cap.read()
        if not ok:
            break

        # OpenCV frames are BGR, which is what Ultralytics expects for arrays,
        # so no color conversion is needed.
        results = model.predict(frame, imgsz=640, device=device, conf=0.25, verbose=False)
        annotated = results[0].plot()

        # Repeat frames when the model is slower than VIDEO_FPS,
        # so the saved clip plays at real speed and lasts the full 8 seconds.
        elapsed = min(time.time() - start, RECORD_SECONDS)
        while frames_written < elapsed * VIDEO_FPS:
            writer.write(annotated)
            frames_written += 1

        cv2.imshow("YOLO26 pose - recording", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"DONE: saved {frames_written / VIDEO_FPS:.1f} seconds to {output_path}")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)  # always save inside the project folder
    if CUSTOM_WEIGHTS.exists():
        record(str(CUSTOM_WEIGHTS), OUTPUT_DIR / "successful_attempt.mp4")
    else:
        record(BASE_WEIGHTS, OUTPUT_DIR / "failed_attempt.mp4")
