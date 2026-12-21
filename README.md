# PathSense: an offline AI navigation assistant for blind and low-vision people

PathSense turns a camera into spoken guidance. It finds obstacles and people, estimates how far
away they are and in which direction, works out whether the way ahead is free, and decides
**which one thing the user needs to hear next**, all on a normal laptop CPU with no internet.

```
camera ─┬─► YOLOX-s object detector ───┐
        │   (what & where, 80 classes)  ├─► distances in metres ─► tracker ─► 2x3 obstacle zones
        └─► MiDaS depth network ────────┘   (pinhole model +          (IDs,        (head height /
            (how near every pixel is)        depth scale recovery)     approach)    body, L/M/R)
                                                                                       │
                       Windows voice (SAPI) ◄── cue planner, the "reasoning layer" ◄───┘
                       + sonar beeps            (danger score, urgency, no repeats)
```

## What it does

| Feature | What the user hears |
|---|---|
| Obstacle and people alerts | "Chair, 2 metres, slightly left." |
| Urgent warnings (interrupt speech) | "Stop. Table right in front." |
| Safe-path guidance | "Obstacle ahead, bear right." / "Path clear." |
| Head-height obstacles (a white cane misses these) | "Watch your head. Obstacle at head height ahead." |
| Approaching people and vehicles | "Person getting closer, on your left." |
| Read a sign or text (key R) | "The text says: EXIT" |
| Describe the scene (SPACE) | "I can see two people and a chair. The nearest is a person, 2 metres, slightly left. Clear ahead." |
| Colour of clothes or objects (key C) | "Patterned. Mostly navy blue, with white." |
| Sonar mode (key S) | beeps faster and higher as the obstacle ahead gets closer |
| Clock directions (key O) | "Person, 2 metres, at 11 o'clock." |

## Run it

```powershell
cd C:\Users\HP\Desktop\federated-learning\pathsense
.\.venv\Scripts\python.exe run.py
```

First time on a new computer:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\download_models.py
```

Other inputs:

| Command | What it does |
|---|---|
| `run.py --image photo.jpg` | prints what it would say and saves an annotated picture to `results/` |
| `run.py --video walk.mp4` | processes a recorded video |
| `run.py --camera 1` | uses a second (USB) camera |
| `run.py --camera http://PHONE-IP:8080/video` | uses a phone as a chest camera (IP Webcam app) |
| `run.py --record demo.mp4` | also records the screen, as a backup demo video |
| `run.py --sonar --clock` | starts with sonar beeps and clock directions |
| `run.py --fov 78` | sets the camera's field of view if you know it |

Keys in the window: **SPACE** describe, **R** read text, **C** colour, **V** voice on/off,
**S** sonar on/off, **O** clock/words, **K** calibrate (stand 2 m from the camera), **Q** quit.

## Results on this laptop (Intel i5-13420H, CPU only)

From `tools/benchmark.py` (`results/benchmark.md`):

| Stage | Median time |
|---|---|
| Object detection (YOLOX-s) | 112 ms |
| Depth estimation (MiDaS small) | 78 ms |
| Distances + tracking + zones + cue planner | 2 ms |
| **Whole frame (both networks in parallel)** | **115 ms, about 8.7 frames/s** |
| Live on the built-in webcam (1280x720): camera to cue | 145 ms median, 180 ms 95th percentile, 8.2 frames/s |

From `tools/depth_eval.py` (`results/depth_eval.md`), against the laser-accurate (structured-light) depth of the
Middlebury "Motorcycle" scene:

| Measure | Result |
|---|---|
| Rank correlation of predicted vs true depth | 0.79 |
| Median distance error, scale-only fit | 19.4% |
| Median distance error, scale + shift fit | 8.2% |
| Pixels within 25% of true distance | 91% |
| Size-based distance of the motorbike | 2.83 m vs 2.38 m true (19%) |

Tests: `.\.venv\Scripts\python.exe -m pytest tests`: 28 tests, including the real networks on real photos
and the live camera reader (with a simulated slow webcam).

## Project layout

```
run.py                  start here (camera / video / image)
pathsense/
  detector.py           YOLOX-s on ONNX Runtime: letterbox, grid decoding, NMS
  depth.py              MiDaS small on ONNX Runtime: relative inverse depth
  geometry.py           pinhole distance, depth scale recovery, directions, clock positions
  tracker.py            IoU tracker: stable IDs, approach speed
  zones.py              2x3 obstacle grid (head/body x left/middle/right), walking instruction
  planner.py            the reasoning layer: which cue to speak next
  speech.py             offline Windows voice + sonar beeps
  reader.py             OCR (RapidOCR / PaddleOCR models) in reading order
  colours.py            k-means colour naming + pattern detection
  scene.py              one-sentence scene description
  hud.py                the screen shown during the demo
  app.py                main loop: camera thread, parallel inference, keys
  config.py             every threshold in one place
tools/                  model download, benchmark, depth experiment, test video
tests/                  pytest tests and test images
results/                benchmark and evaluation outputs
```

## Honest limitations

- It is a laptop prototype, not a wearable. A phone camera can stand in for a chest camera.
- One camera cannot measure distance directly. Distances are estimates (about 10–20% error) and
  need the right field of view (press K once).
- The detector knows 80 COCO object classes. It has no "door", "stairs" or "pole" class; those are
  still caught as obstacles by the depth zones, but not named. Signs like EXIT can be read with R.
- Steps down (kerbs, stairs) are not detected.
- Not a medical device: for research and demonstration only.

## Credits

YOLOX (Megvii, Apache-2.0), MiDaS v2.1 (Intel ISL, MIT), RapidOCR / PaddleOCR (Apache-2.0),
ONNX Runtime (Microsoft, MIT), OpenCV (Apache-2.0). Test images and the Middlebury scene come with
scikit-image. The idea of a head-height/ground zone grid was inspired by existing assistive
wearable concepts; this implementation is our own.
