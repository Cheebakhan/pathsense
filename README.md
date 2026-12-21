# PathSense: an offline AI navigation assistant for blind and low-vision people

PathSense turns a camera into spoken guidance. It finds obstacles and people, estimates how far
away they are and in which direction, works out whether the way ahead is free, and decides
**which one thing the user needs to hear next**, all on a normal laptop CPU with no internet.

![PathSense running on a recorded walk: a person walking towards the camera is detected with a distance, the depth map is on the right, and the spoken cues are listed at the bottom](results/demo_walk.jpg)

**Demo video (1 min 45 s):** https://drive.google.com/file/d/1lL5GPE23NGlWnSR84p50cCatNl0-6XHk/view

## Problem statement

A white cane finds obstacles on the ground, about one step ahead. It cannot tell a blind or
low-vision person what an obstacle is, how far away it is, whether someone is walking towards
them, or that something is at **head height** (an open cupboard door, a sign, a branch).
Commercial assistive devices are expensive and many need the internet.

PathSense asks: **can one ordinary camera and a laptop CPU give useful, timely spoken guidance,
fully offline?** That needs three computer-vision problems solved in real time: *what* is in
front (object detection), *how far* it is from a single camera (monocular depth + geometry),
and *where the free path is*, followed by a decision about which single cue to speak.

## Datasets used

No model was trained from scratch; the networks are pretrained, and our work is the pipeline
around them, the geometry, the reasoning layer and the evaluation.

| Data | Used for |
|---|---|
| **COCO 2017** (80 everyday object classes) | Training data of the pretrained YOLOX-s detector |
| Mix of 10 depth datasets (MiDaS v2.1) | Training data of the pretrained MiDaS small depth network |
| **Middlebury 2014 "Motorcycle"** stereo scene, with true depth from structured light (via scikit-image) | Our depth-accuracy evaluation (`tools/depth_eval.py`) |
| scikit-image test photos (astronaut, cat, coffee), a rendered EXIT sign and text page | Automated tests of the real networks and the OCR (`tests/`) |
| Synthetic approach video (`tools/make_test_video.py`) | Testing the tracker and the cue planner over time |
| Intel IoT DevKit sample videos (CC BY 4.0) | People walking in corridors, for the demo video |

## Approach

```
camera ─┬─► YOLOX-s object detector ───┐
        │   (what & where, 80 classes)  ├─► distances in metres ─► tracker ─► 2x3 obstacle zones
        └─► MiDaS depth network ────────┘   (pinhole model +          (IDs,        (head height /
            (how near every pixel is)        depth scale recovery)     approach)    body, L/M/R)
                                                                                       │
                       Windows voice (SAPI) ◄── cue planner, the "reasoning layer" ◄───┘
                       + sonar beeps            (danger score, urgency, no repeats)
```

1. **Object detection (YOLOX-s, ONNX Runtime):** letterbox to 640×640, decode the anchor-free
   grid predictions (8,400 cells, strides 8/16/32), then Non-Maximum Suppression.
2. **Monocular depth (MiDaS v2.1 small):** relative inverse depth for every pixel. Runs in
   parallel with the detector on a second thread.
3. **Metres from one camera:** the pinhole model gives the distance of objects of known size
   (`distance = focal length × real height ÷ pixel height`); those distances calibrate the depth
   map by least squares (`1/Z = a·v + b`), so every pixel, even an unnamed wall or pole, gets metres.
4. **Tracking:** IoU matching keeps an ID per object; a line fitted to its distance over ~1.2 s
   gives its approach speed.
5. **Free-path zones:** a 2 × 3 grid (head / body height × left / middle / right). A zone is
   blocked if something is nearer than 1.3 m, with 3-frame hysteresis against flicker.
6. **Reasoning layer:** a danger score (class × proximity × centrality × approach) and rules
   (urgent warnings interrupt, no repeats within 8 s unless 25% closer, a warning is never cut
   off by the next one) choose the single cue to speak.
7. **Offline speech** (Windows SAPI), plus OCR (DBNet + CRNN), colour naming (k-means in CIE Lab)
   and a one-sentence scene description on demand.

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

## Setup and run

Needs Windows (for the offline voice), Python 3.10 or newer and a webcam. First time:

```powershell
git clone https://github.com/Cheebakhan/pathsense.git
cd pathsense
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\download_models.py
```

Then start it:

```powershell
.\.venv\Scripts\python.exe run.py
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

## Sample output

| A person very close and in the path | A motorbike in a garage (distance from its known size) |
|---|---|
| ![Urgent warning for a person very close](results/astronaut_pathsense.jpg) | ![Motorbike, 1.5 metres, ahead](results/motorcycle_room_pathsense.jpg) |
| Spoken: *"Careful. Person very close, slightly left."* | Spoken: *"Motorbike, 1.5 metres, ahead."* |

On a recorded corridor walk the cues were, in order: *"Person, 2.5 metres, ahead."* →
*"Stop. Person right in front."* → *"Person, 1.5 metres, ahead."* → *"Path clear."*

![Depth evaluation against the Middlebury ground truth](results/depth_eval.png)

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

Tests: `.\.venv\Scripts\python.exe -m pytest tests`: 30 tests, all passing, including the real networks on real photos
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

## Key challenges

- **Distance from one camera.** A single image has no scale. Solved by combining known object
  sizes (pinhole model) with the depth network and fitting the depth scale to them.
- **Speed on a CPU.** Two networks per frame; running them in parallel threads gives 115 ms per
  frame instead of about 190 ms.
- **Talking too much.** Announcing everything floods the user; the reasoning layer picks one cue
  and never cuts a warning off with the next one.
- **Flicker.** Zone states and distances jump from frame to frame; hysteresis and tracking smooth them.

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
