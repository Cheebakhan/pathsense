"""PathSense main loop.

Per frame:
    camera -> [ object detector | depth network ]  (run in parallel on 2 threads)
           -> distances (pinhole + depth scale) -> tracker -> 2x3 zones
           -> cue planner (the reasoning layer) -> voice / sonar
           -> screen
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from . import hud
from .colours import colour_phrase
from .config import AppConfig
from .depth import DepthEstimator, NearnessNormalizer
from .detector import ObjectDetector
from .geometry import CameraModel, DistanceEstimator
from .planner import CuePlanner
from .reader import TextReader, text_phrase
from .scene import describe_scene
from .speech import Sonar, Speaker
from .tracker import IouTracker
from .zones import ZoneAnalyzer

CALIBRATION_FILE = C.ROOT / "calibration.json"
WINDOW = "PathSense"


@dataclass
class FrameResult:
    dets: list
    inv_depth: np.ndarray
    nearness: np.ndarray
    zones: object
    cue: object = None
    timings: dict = field(default_factory=dict)


# ---------------------------------------------------------------- frame sources
class CameraSource:
    """Reads the camera on its own thread and always hands out the NEWEST frame.
    Without this, OpenCV queues old frames and the cues would describe the past."""

    def __init__(self, source, width, height, cap=None):
        if cap is None:
            src = int(source) if str(source).isdigit() else source
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap = cap
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {source}")
        self.frame, self.t, self.seq = None, 0.0, 0
        self._ready = threading.Condition()
        self._stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._ready:
                self.frame, self.t, self.seq = frame, time.perf_counter(), self.seq + 1
                self._ready.notify_all()

    def read(self, last_seq):
        """Waits for a frame newer than last_seq. Returns None if the camera sends nothing
        (5 s for the first frame, while the camera warms up; 2 s after that)."""
        with self._ready:
            timeout = 5.0 if self.frame is None else 2.0
            ok = self._ready.wait_for(lambda: self.frame is not None and self.seq != last_seq,
                                      timeout=timeout)
            if not ok:
                return None
            return self.frame, self.t, self.seq

    def close(self):
        self._stop = True
        self.cap.release()


class VideoSource:
    """A video file, every frame in order; time comes from the frame number."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.seq = 0

    def read(self, last_seq):
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.seq += 1
        return frame, self.seq / self.fps, self.seq

    def close(self):
        self.cap.release()


# ---------------------------------------------------------------- the app
class PathSense:
    def __init__(self, cfg: AppConfig = None, voice=True):
        self.cfg = cfg or AppConfig()
        self.detector = ObjectDetector(C.DETECTOR_MODEL, score_thr=self.cfg.det_score,
                                       threads=self.cfg.det_threads)
        self.depth = DepthEstimator(C.DEPTH_MODEL, out_width=self.cfg.depth_width,
                                    threads=self.cfg.depth_threads)
        self.normalizer = NearnessNormalizer()
        cam = self.cfg.camera
        calib = self._load_calibration()
        self.camera = CameraModel(cam.width, cam.height, calib.get("hfov_deg", cam.hfov_deg))
        self.distances = DistanceEstimator(self.camera)
        if "depth_prior" in calib:
            self.distances.prior_scale = calib["depth_prior"]
            self.distances.reset()
        self.tracker = IouTracker()
        self.zones = ZoneAnalyzer(self.cfg.zones)
        self.planner = CuePlanner(self.cfg.planner)
        self.speaker = Speaker(enabled=voice and self.cfg.voice, rate=self.cfg.voice_rate)
        self.sonar = Sonar(enabled=self.cfg.sonar)
        self.pool = ThreadPoolExecutor(max_workers=2)       # detector + depth in parallel
        self.side_pool = ThreadPoolExecutor(max_workers=1)  # OCR, off the main loop
        self._reader = None
        self._reader_future = self.side_pool.submit(TextReader)  # load OCR models in the background
        self._ocr_job = None
        self.message = ""
        self._fps = 0.0
        self.last = None

    # ------------------------------------------------------------ calibration
    @staticmethod
    def _load_calibration() -> dict:
        try:
            return json.loads(CALIBRATION_FILE.read_text())
        except Exception:
            return {}

    def calibrate(self, true_distance=2.0):
        """One person stands exactly `true_distance` metres away. From their size in the image we
        solve the camera's focal length (field of view), and from their depth-map value we get a
        better starting depth scale. Both are saved to calibration.json for next time."""
        people = [d for d in (self.last.dets if self.last else []) if d.name == "person"]
        if not people:
            return "Calibration: stand two metres from the camera, fully in view, then press K."
        p = max(people, key=lambda d: d.height)
        x1, y1, x2, y2 = p.box
        old_fov = self.camera.hfov_deg
        if (y2 - y1) / max(x2 - x1, 1) >= 2.0:
            fov = self.camera.calibrate(y2 - y1, C.KNOWN_HEIGHTS["person"], true_distance)
        else:
            fov = self.camera.calibrate(x2 - x1, C.PERSON_WIDTH_M, true_distance)
        if not 40.0 <= fov <= 120.0:   # no laptop or phone camera is outside this range
            self.camera.set_fov(old_fov)
            return "Calibration failed. Stand two metres away with your whole body in view, then press K."
        v = p.extra.get("inv_depth", 0.0)
        if v > 0:
            self.distances.prior_scale = (1.0 / true_distance) / v
        self.distances.reset()   # re-learn the depth scale with the new focal length
        CALIBRATION_FILE.write_text(json.dumps({"hfov_deg": fov, "depth_prior": self.distances.prior_scale}))
        return f"Calibrated. Field of view {fov:.0f} degrees."

    # ------------------------------------------------------------ per frame
    def process(self, frame, t, t_capture=None):
        t0 = time.perf_counter()
        t_capture = t0 if t_capture is None else t_capture

        def timed(fn):
            s = time.perf_counter()
            out = fn(frame)
            return out, 1000 * (time.perf_counter() - s)

        f_det = self.pool.submit(timed, self.detector.detect)
        f_dep = self.pool.submit(timed, self.depth.estimate)
        dets, det_ms = f_det.result()
        inv_depth, depth_ms = f_dep.result()
        t1 = time.perf_counter()
        nearness = self.normalizer(inv_depth)
        self.distances.update(dets, inv_depth, nearness, frame.shape, t)
        self.tracker.update(dets, t)
        zones = self.zones.update(inv_depth, nearness, dets, self.distances, frame.shape)
        cue = self.planner.update(dets, zones, t, self.speaker.speaking, self.speaker.saying_warning)
        if cue is not None:
            self.speaker.say(cue.text, cue.urgent, cue.reason, warning=cue.urgent)
        self.sonar.set_distance(zones.nearest_ahead_m)
        t2 = time.perf_counter()
        timings = {"det_ms": det_ms, "depth_ms": depth_ms, "plan_ms": 1000 * (t2 - t1),
                   "total_ms": 1000 * (t2 - t_capture)}
        self.last = FrameResult(dets, inv_depth, nearness, zones, cue, timings)
        return self.last

    def status(self):
        return {"zone_cfg": self.cfg.zones, "fps": self._fps, "voice": self.speaker.enabled,
                "sonar": self.sonar.enabled, "direction_style": self.planner.direction_style,
                "depth_mode": self.distances.mode, "fov": self.camera.hfov_deg,
                "message": self.message}

    def render(self, frame, res):
        return hud.render(frame, res, self.status(), self.speaker.log)

    # ------------------------------------------------------------ keys
    def handle_key(self, key, frame) -> bool:
        """Returns False when the user wants to quit."""
        if key in (ord("q"), 27):
            return False
        if key == ord(" ") and self.last is not None:
            self.speaker.say(describe_scene(self.last.dets, self.last.zones), True, "you asked: describe")
        elif key == ord("r"):
            self.message = "Reading text..."
            self._ocr_job = self.side_pool.submit(self._read_text, frame.copy())
        elif key == ord("c"):
            self.speaker.say(colour_phrase(frame), True, "you asked: colour")
        elif key == ord("v"):
            on = self.speaker.toggle()
            self.message = f"Voice {'on' if on else 'off'}"
        elif key == ord("s"):
            on = self.sonar.toggle()
            self.message = f"Sonar beeps {'on' if on else 'off'}"
        elif key == ord("o"):
            self.planner.direction_style = "clock" if self.planner.direction_style == "words" else "words"
            self.message = f"Directions: {self.planner.direction_style}"
        elif key == ord("k"):
            msg = self.calibrate()
            self.message = msg
            self.speaker.say(msg, True, "calibration")
        return True

    def _read_text(self, frame):
        if self._reader is None:
            self._reader = self._reader_future.result()
        return text_phrase(self._reader.read(frame))

    def _poll_jobs(self):
        if self._ocr_job is not None and self._ocr_job.done():
            try:
                self.speaker.say(self._ocr_job.result(), True, "you asked: read text")
            except Exception as exc:
                self.speaker.say("Sorry, I could not read the text.", True, f"OCR error {exc}")
            self.message = ""
            self._ocr_job = None

    # ------------------------------------------------------------ main loop
    def run(self, source, headless=False, max_frames=None, record=None, video=False):
        src = VideoSource(source) if video else CameraSource(source, self.cfg.camera.width, self.cfg.camera.height)
        writer = None
        seq, n, t_prev = -1, 0, None
        if not headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, hud.W, hud.H)
        self.speaker.say("PathSense ready.", False, "start-up")
        try:
            while True:
                got = src.read(seq)
                if got is None:
                    if not video:
                        print("Camera stopped sending frames. Is another app (Teams, Zoom, Camera) using it?")
                    break
                frame, t, seq = got
                if self.cfg.mirror:
                    frame = cv2.flip(frame, 1)
                res = self.process(frame, t, None if video else t)
                now = time.perf_counter()
                if t_prev is not None:
                    self._fps = 0.9 * self._fps + 0.1 / max(now - t_prev, 1e-3)
                t_prev = now
                self._poll_jobs()
                canvas = self.render(frame, res)
                if record:
                    if writer is None:
                        Path(record).parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(str(record), cv2.VideoWriter_fourcc(*"mp4v"), 8, (hud.W, hud.H))
                    writer.write(canvas)
                if not headless:
                    cv2.imshow(WINDOW, canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255 and not self.handle_key(key, frame):
                        break
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                n += 1
                if max_frames and n >= max_frames:
                    break
        finally:
            src.close()
            if writer is not None:
                writer.release()
            self.sonar.close()
            if not headless:
                cv2.destroyAllWindows()
        return n
