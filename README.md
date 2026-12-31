# Hand Keypoints — YOLO26 Pose (TCDS26 / DL6)

Train a **YOLO26-pose** model to detect **21 hand keypoints** using the
Ultralytics `hand-keypoints` dataset (26,768 images; labels were generated
with Google MediaPipe). This is a transfer-learning exercise: start from a
COCO-pose checkpoint and fine-tune on hands.

## Setup (uv)

This project is managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # create .venv and install pinned deps from uv.lock
```

That's it — no manual pip, no virtualenv juggling. uv reads
pyproject.toml + uv.lock and builds a reproducible environment.

## Run

```bash
uv run train.py                              # yolo26n-pose, 100 epochs, imgsz 640
uv run train.py --model yolo26s-pose.pt --epochs 50
uv run train.py --device cpu                 # no GPU
uv run train.py --predict https://ultralytics.com/images/bus.jpg
```

The dataset (`hand-keypoints.yaml`) ships with `ultralytics` and
**auto-downloads (~369 MB)** into `./datasets/` the first time you train.
Outputs (weights, plots, predictions) land in `./runs/pose/`.

## What to hand in

1. Your trained `best.pt` (under `runs/pose/train*/weights/`).
2. The validation metrics (pose mAP50-95 / mAP50).
3. 3-4 inference images showing the 21-point skeleton.
4. A short reflection: how does this compare to **MediaPipe Hands**
   (accuracy, and the single-stage vs. top-down behavior in crowded frames)?

## Notes

- **2D only.** `hand-keypoints.yaml` uses `kpt_shape: [21, 3]`, where the
  third value is a **visibility** flag - not a z/depth coordinate.
  Ultralytics' pose head regresses only (x, y). Getting true 3D would require
  multi-view triangulation or an architecture change, not just adding a column
  to the labels.
- **License.** `ultralytics` is **AGPL-3.0**. Fine for coursework; don't drop
  it into anything you later distribute closed-source.
- **Reproducibility.** Versions are pinned in `uv.lock` (ultralytics 8.4.78,
  torch 2.12.1). Run `uv lock --upgrade` only if you intend to bump them.
