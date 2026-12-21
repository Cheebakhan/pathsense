# How to present and explain PathSense

Keep `README.md` and the `results/` folder open in another window. Numbers in **bold** below come from
real runs on this laptop (17 Dec): you can say them with confidence.

---

## 1. The one-minute explanation (say this first)

> "Our project is **PathSense, an AI navigation assistant for blind and low-vision people**.
> A camera looks ahead, and the laptop speaks short cues like *'Chair, 2 metres, slightly left'*
> or *'Stop. Person right in front.'*
>
> It runs **two neural networks at the same time**: **YOLOX** finds objects (80 everyday
> classes, people, chairs, cars and so on), and **MiDaS** estimates how near every pixel is from a single camera.
>
> One camera cannot measure distance, so we **combine** them: for objects of known size, like a person
> (about 1.7 m tall), we use the **pinhole camera formula** to get metres, and we use those objects to
> **calibrate the depth map**, so every pixel gets a distance, even walls and poles the detector has no name for.
>
> We split the view into a **2 × 3 grid**: head height and body height, left, middle and right, to find a
> free path. A white cane can't feel obstacles at head height; our system can.
>
> Finally, a **reasoning layer** decides *which one thing* the user needs to hear next, so it doesn't talk
> non-stop: urgent dangers interrupt, the same object isn't repeated, small things like cups are ignored.
>
> It also reads signs aloud, describes the scene and names clothing colours, **all offline on the laptop,
> about 115 milliseconds per frame.**"

---

## 2. Your real results

**Speed** (`results/benchmark.md`, Intel i5-13420H, CPU only, 1280×720):
- Object detection **112 ms**, depth **78 ms**, all our own logic **2 ms**.
- Both networks run **in parallel**, so a whole frame takes **115 ms, about 8.7 frames per second**.
  Run one after the other they would take about 190 ms.
- **Live on the built-in webcam: 8.2 frames per second, and each cue is decided 145 ms after the camera
  captures the frame** (180 ms at worst): well under the 300 ms target.

**Depth accuracy** (`results/depth_eval.md` + `depth_eval.png`), against the Middlebury "Motorcycle"
scene, whose true depth was measured with structured light:
- The network puts things in the right near/far **order**: rank correlation **0.79**.
- Distance error with only one known object (scale fit): **19.4%** median.
- With objects at several distances (scale + shift fit): **8.2%** median; **91%** of pixels within 25%.
- Size-based distance of the motorbike: **2.83 m**, true **2.38 m** (19% error).
  With the wrong field of view it would have said 1.51 m, *"which is why we calibrate the camera."*

**Tests:** 28 automated tests pass (`pytest tests`), including the real networks on real photos
(person, cat, cup and motorbike detected, the EXIT sign read correctly) and the live camera reader.

---

## 3. Tonight and tomorrow morning: checklist

1. **Charge the laptop** (it was at 21%). In the demo, keep the charger **plugged in** and set
   Windows power mode to **Best performance**: the networks run slower on battery.
2. Run it once: `.\.venv\Scripts\python.exe run.py`. Check you hear "PathSense ready."
3. **Calibrate**: one person stands **exactly 2 m** from the camera (measure it), whole body in view.
   Press **K**. It says "Calibrated. Field of view __ degrees" and remembers it (`calibration.json`).
4. Print or show on a phone a big sign that says **EXIT** (for the text-reading demo).
5. Bring a shirt or jacket with a clear colour (for the colour demo).
6. **Record a backup video** tonight in case something fails tomorrow:
   `.\.venv\Scripts\python.exe run.py --record results\demo_backup.mp4`, then do the demo below once.
7. Close Teams, Zoom and the Windows Camera app: only one program can use the camera.

---

## 4. The live demo (about 5 minutes)

The webcam sits above the screen, so the camera looks at the same people who look at the screen.
Say: *"Imagine the laptop is the person wearing the camera; left and right are from the camera's point of view."*

**Important:** while you sit or stand close in front of the laptop, it sees *you* as an obstacle and says
"Stop. Person right in front" (it repeats every 15 s at most). Press **V** to mute it while you explain, and
**V** again just before the walk-in demo. Even better, stand to the side of the laptop while you talk.

| Step | Do this | Say / point at |
|---|---|---|
| 1 | Start `run.py`, show the screen | "Left: camera view with boxes and the 2×3 zone grid. Right: the depth map, bright means near. Bottom: everything it said and **why**." |
| 2 | A classmate walks slowly from ~4 m towards the laptop | It says "Person, 3 metres, ahead", then "Person getting closer", then "Careful/Stop. Person right in front." Point at the distance on the box and the *by size* label. |
| 3 | Put a chair about 1 m in front | "Stop. Chair right in front." The middle zones turn red. |
| 4 | Move the chair to one side | "Obstacle ahead, bear left/right" then "Path clear." *"It found the free side using the depth zones."* |
| 5 | Hold a bag or board at head height, about 1 m away, lower part clear | "Watch your head." *"A white cane would miss this."* |
| 6 | Press **SPACE** | Full scene description. |
| 7 | Hold up the EXIT sign, press **R** | "The text says: EXIT". |
| 8 | Hold the shirt in the centre, press **C** | "Plain/Patterned. Mostly ... ". |
| 9 | Press **S**, move your hand towards the camera | The sonar beeps get faster. Press S again to stop. |
| 10 | Open `results/benchmark.md` and `results/depth_eval.png` | *"We didn't just build it, we measured it."* |

Optional "wearable" demo: install the **IP Webcam** app on an Android phone, same Wi-Fi as the laptop,
then `run.py --camera http://PHONE-IP:8080/video`. Hold the phone at your chest and walk towards a chair.
Test this tonight before promising it.

---

## 5. How it works, file by file

### `run.py` and `app.py`: the main loop
- A **camera thread** keeps only the **newest** frame. *"Otherwise OpenCV queues old frames and the voice would describe the past."*
- Each frame: the detector and the depth network run **in parallel** on two threads (6 + 4 CPU threads), then our logic, then the voice and the screen.

### `detector.py`: what is there? (YOLOX-s)
- A one-stage, **anchor-free** CNN detector trained on **COCO** (80 classes).
- Input is **letterboxed** to 640×640 (resized without stretching, padded with grey).
- It predicts on 3 grids (strides 8, 16, 32 → 80×80 + 40×40 + 20×20 = **8400 cells**). Each cell gives a box, an
  objectness score and 80 class probabilities. We **decode**: `centre = (offset + cell) × stride`, `size = exp(value) × stride`.
- **NMS (Non-Maximum Suppression)** removes duplicate boxes: keep the best box, delete boxes that overlap it
  by more than 45% **IoU** (overlap area ÷ combined area), repeat.

### `depth.py`: how near is every pixel? (MiDaS small)
- Trained on many datasets to estimate depth from **one image**, using cues like perspective, size and occlusion.
- It outputs **relative inverse depth**: bigger = nearer, but with **unknown scale and offset**.

### `geometry.py`: from pixels to metres (the most important idea)
- **Pinhole model**: `distance = focal_length_px × real_height_m ÷ height_in_pixels`.
  The focal length comes from the field of view: `f = (width / 2) ÷ tan(FOV / 2)`.
- People: height 1.70 m if the whole body is visible, otherwise shoulder width 0.5 m.
- **Cut-off objects**: if a box touches the image edge, we see only part of it, so the formula gives an
  **upper limit** ("it can't be further than this"). That keeps working when an obstacle fills the whole view.
- **Scale recovery**: each object with a known distance tells us `1/Z = a·v + b`. With one object we fit `a`;
  with objects at different distances we fit `a` and `b` by **least squares**. Now every pixel has metres.
- Direction: `angle = atan((x − centre) ÷ f)`, spoken as "ahead / slightly left / on your left" or as clock positions.

### `tracker.py`: the same object over time
- Matches boxes between frames by **IoU**, so each object keeps an ID.
- Fits a straight line to its distance over the last ~1.2 s: the slope is its **approach speed**.

### `zones.py`: where can I walk? (the 2 × 3 grid)
- HEAD band and BODY band × left/middle/right. For each zone: the **90th-percentile** nearness (a robust "closest point"), converted to metres.
- A zone is **blocked** if something is closer than **1.3 m**. A zone must change for **3 frames in a row** before we believe it (**hysteresis**: no flickering).
- Middle free → "Clear ahead". Middle blocked → go to the free side with more room. Head-middle blocked but body clear → head-height warning.

### `planner.py`: the reasoning layer (what to say next)
- **Danger score** = class weight × proximity (2 ÷ distance) × centrality × approach.
  *"A car matters more than a chair, close more than far, in front more than at the side."*
- Rules: **urgent** (within 1 m, in front) interrupts at once, but never another warning: that one is
  allowed to finish first, so the user never hears half a word; otherwise wait for the voice to be free and
  2 s since the last cue; never repeat the same object within 8 s **unless it is 25% closer**; never
  announce small objects (cups, phones) while walking; say "Path clear" when the path opens; reassure after 12 s of silence.
- The screen shows **why** each cue was chosen.

### `speech.py`
- Windows' built-in **offline** voice (SAPI). Asynchronous, so the camera never waits for the voice.
  Urgent cues **purge** what is being said (except a warning still in progress, see above).
  "Busy" is measured from the moment text is sent, because the voice takes ~0.2 s to start.
  Sonar: beeps every 0.06–0.9 s depending on distance.

### `reader.py`, `colours.py`, `scene.py`
- **OCR**: one network finds text regions (DBNet), another reads each line (CRNN); we sort lines top-to-bottom, left-to-right.
- **Colours**: centre of the image → **CIE Lab** colour space (distances match human perception) → **k-means** with k = 3 →
  each cluster named by the nearest colour in a palette. Many **Canny edges** → "Patterned".
- **Scene**: counts objects, names the nearest one, adds the path state.

---

## 6. Questions the teacher may ask

**"Isn't this just YOLO + text-to-speech from GitHub?"**
"Detection is one of five parts. The harder parts are ours: getting **metres from one camera** (pinhole +
depth-scale recovery, measured at 8–19% error), the **head-height zone grid**, and the **reasoning layer**
that decides what to say, so the user isn't flooded. We also measured speed and accuracy."

**"How can one camera know distance?"**
"Two ways, combined. Objects of known size → pinhole formula. The depth network → relative depth, which
we convert to metres using those objects. Without any known object we start from a scale we measured on a
real scene with ground truth, and the screen says 'rough default'."

**"Why MiDaS and not Depth Anything V2?"**
"Speed on a CPU: MiDaS small takes ~78 ms. Depth Anything is more accurate but several times heavier. Both
are ONNX models, so swapping one for the other is a one-file change."

**"Why not use a language model (like Gemma) to decide what to say?"**
"On a laptop CPU it would take seconds per answer, and its output isn't predictable. For safety cues we
want **deterministic, explainable, 2-millisecond** rules that we can test, and we have tests for them."

**"Why ONNX Runtime, not PyTorch or MediaPipe?"**
"It's fast on CPU and small to install. Also a real constraint: **Windows Smart App Control blocked
MediaPipe's library** on this laptop, while ONNX Runtime is signed by Microsoft."

**"What is NMS / IoU?"** See §5 `detector.py`.

**"How accurate is the detector?"**
"YOLOX-s scores about 40 mAP on the COCO benchmark (published by its authors). On our test photos it found
the person, cat, cup and motorbike with 90–94% confidence."

**"Is it real time?"**
"About 8.7 frames per second, 115 ms per frame. For walking speed (about 1.2 m/s) that is a fresh check every 14 cm."

**"What about privacy?"**
"Everything runs on the device. No internet, no frames saved (unless you use `--record`)."

**"Where did the idea come from?"** Be honest:
"Assistive wearables for blind people are an active research area. We saw a concept project that used a
Jetson board, and we designed and built our own version that runs on a normal laptop."

**"What would you add with more time?"**
"Detect steps and kerbs (ground-plane estimation), name doors and poles with an open-vocabulary detector,
run it on a phone or a Jetson as a real wearable, add vibration feedback, and test it with blind users."

---

## 7. If something goes wrong during the demo

| Problem | Fix |
|---|---|
| "Could not open camera" | Close Teams/Zoom/Camera app. Try `run.py --camera 1`. |
| No voice | Turn the volume up. Press **V** (voice may be off). |
| It keeps warning about *you* | You are in front of the camera: step to the side, or press **V** to mute while you talk. |
| Slow (under 5 frames/s) | Plug in the charger, power mode Best performance, close the browser. |
| Distances clearly wrong | Re-calibrate: person at exactly 2 m, press **K**. |
| Talks too much or too little | Change `PlannerConfig` in `pathsense/config.py` (`min_gap_s`, `repeat_after_s`). |
| Says "Path blocked" in an empty room | The depth scale is still on its rough default: let a person walk into view once, or press K. |
| Anything else | Play `results\demo_backup.mp4` and explain the parts from §5. |

---

## 8. Limitations (say them before the teacher does)

- A laptop prototype, not yet a wearable.
- Distances are estimates (roughly 10–20% error) and depend on calibration.
- It cannot name doors, stairs or poles (they are not COCO classes), though the depth zones still treat them as obstacles.
- It does not detect drops (stairs going down, kerbs).
- Not tested with blind users yet: that would be the next step before anyone relies on it.
