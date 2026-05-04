# VisionLane

**Real-time vehicle detection, tracking, and directional counting from traffic video** — built for hackathons and rapid prototyping on a laptop CPU.

VisionLane runs **YOLOv3 (Darknet via OpenCV DNN)** on each frame, associates detections with persistent IDs using a **centroid tracker with class-aware matching and missed-frame tolerance**, then counts vehicles when their centroid **crosses a configurable virtual line** (up vs down). Results are exported to **CSV** for dashboards or further analytics.

---

## Why VisionLane

| Capability | Details |
|------------|---------|
| **Detection** | COCO-trained YOLOv3 — focused on `car`, `motorbike`, `bus`, `truck` |
| **Tracking** | Euclidean-distance tracker with per-class matching + TTL for occlusions |
| **Counting** | Line-cross events from previous vs current centroid (not “inside a band” heuristics) |
| **Ops-friendly** | CLI flags for paths, thresholds, geometry, headless vs preview |

---

## Architecture (high level)

```text
Video frames → preprocess / resize → YOLOv3 inference → NMS
       → tracker.update(boxes) → per-ID centroid history
       → line-cross logic → cumulative up/down counts per class → CSV
```

---

## Tech stack

- **Python 3**
- **OpenCV** (`cv2.dnn`) — Darknet YOLOv3 inference
- **NumPy** — tensor / detection handling

---

## Repository layout

```text
vehicle_count.py   # CLI entrypoint: detection, counting, overlay, CSV export
tracker.py         # EuclideanDistTracker (class-aware, missed-frame tolerance)
coco.names         # COCO class labels (ships with repo)
yolov3-320.cfg     # YOLOv3 320 network definition (ships with repo)
requirements.txt   # Python dependencies
```

Large artifacts are **not** committed (see `.gitignore`): download weights and provide your own video locally.

---

## Quick start

### 1. Clone and environment

```bash
git clone https://github.com/Shreya-Shri-D/VisionLane.git
cd VisionLane
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add YOLO weights and a video

Place in the project directory (or pass paths via CLI):

- **`yolov3-320.weights`** — official YOLOv3 320 weights compatible with `yolov3-320.cfg`
- **`test.mp4`** — your traffic footage (filename can be changed with `--input`)

### 3. Run

**Live preview (window):**

```bash
python vehicle_count.py --show
```

**Headless (batch process full video, write CSV):**

```bash
python vehicle_count.py
```

Default output: **`vehicle_count.csv`** (`--output-csv` to change).

---

## CLI reference

| Argument | Default | Purpose |
|----------|---------|---------|
| `--input` | `test.mp4` | Input video path |
| `--cfg` | `yolov3-320.cfg` | Darknet cfg |
| `--weights` | `yolov3-320.weights` | Darknet weights |
| `--names` | `coco.names` | Class names file |
| `--output-csv` | `vehicle_count.csv` | Output CSV path |
| `--conf-thresh` | `0.5` | Detection confidence |
| `--nms-thresh` | `0.4` | NMS IoU threshold |
| `--line-position` | `225` | Counting line **y** (pixels in resized frame) |
| `--line-offset` | `15` | Half-width of crossing corridor |
| `--scale` | `0.5` | Resize factor before inference |
| `--max-distance` | `35` | Max px distance to match same track |
| `--max-missed` | `12` | Frames to keep a track without detection |
| `--show` | off | OpenCV preview window |

Full example:

```bash
python vehicle_count.py \
  --input test.mp4 \
  --cfg yolov3-320.cfg \
  --weights yolov3-320.weights \
  --names coco.names \
  --output-csv vehicle_count.csv \
  --line-position 225 \
  --line-offset 15 \
  --conf-thresh 0.5 \
  --nms-thresh 0.4 \
  --show
```

---

## Output

`vehicle_count.csv` contains one row per direction with per-class totals:

| direction | Car | Motorbike | Bus | Truck |
|-----------|-----|-----------|-----|-------|
| up | … | … | … | … |
| down | … | … | … | … |

Tune `--line-position` and `--line-offset` so the corridor matches your road geometry in the resized frame.

---

## Performance notes

- Inference dominates runtime on CPU; lower `--scale` or use smaller input sizes if needed.
- For crowded scenes, consider raising `--max-distance` / `--max-missed` slightly (trade-off vs ID switches).

---

## Roadmap

- Optional annotated **output video** export
- Stronger trackers (e.g. ByteTrack) for dense traffic
- ROI polygons instead of a single horizontal line

---

## Author

**Shreya Shri Devaraj** — [shreyashri.devaraj@gmail.com](mailto:shreyashri.devaraj@gmail.com)

---

## License

This project is provided as-is for educational and hackathon use. Verify YOLO / dataset licenses for your deployment context.
