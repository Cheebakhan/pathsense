"""Every tunable number in PathSense, in one place."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
DETECTOR_MODEL = MODEL_DIR / "yolox_s.onnx"
DEPTH_MODEL = MODEL_DIR / "midas_small.onnx"
RESULTS_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"

# Typical real heights in metres. Used with the pinhole camera model to measure distance:
#     distance = focal_length_px * real_height_m / height_in_image_px
KNOWN_HEIGHTS = {
    "person": 1.70, "bicycle": 1.05, "car": 1.50, "motorcycle": 1.10, "bus": 3.0, "truck": 3.0,
    "chair": 0.90, "couch": 0.85, "bench": 0.85, "dining table": 0.75, "bed": 0.60,
    "potted plant": 0.60, "dog": 0.55, "cat": 0.28, "suitcase": 0.65, "backpack": 0.45,
    "refrigerator": 1.75, "toilet": 0.75, "fire hydrant": 0.75, "tv": 0.55, "bottle": 0.25,
    "cup": 0.11, "laptop": 0.24,
}
PERSON_WIDTH_M = 0.50  # shoulder width, used when only the upper body is visible

# How much each object matters to someone walking (0..1). Not listed -> DEFAULT_WEIGHT.
CLASS_WEIGHT = {
    "car": 1.0, "bus": 1.0, "truck": 1.0, "motorcycle": 1.0, "train": 1.0, "bicycle": 0.9,
    "person": 0.8, "dog": 0.75, "horse": 0.8, "cow": 0.8, "chair": 0.7, "bench": 0.7,
    "dining table": 0.7, "couch": 0.6, "bed": 0.5, "potted plant": 0.6, "fire hydrant": 0.7,
    "suitcase": 0.6, "refrigerator": 0.6, "toilet": 0.5, "sink": 0.4, "cat": 0.5,
    "backpack": 0.35, "umbrella": 0.4, "tv": 0.35, "stop sign": 0.5, "traffic light": 0.5,
}
DEFAULT_WEIGHT = 0.3
# Things that can move by themselves. Only these get "getting closer" warnings: when YOU walk
# towards a chair it also gets closer, and that is handled by re-announcing its distance instead.
MOVING_CLASSES = {"person", "dog", "cat", "horse", "cow", "bicycle", "motorcycle", "car", "bus", "truck"}
# Too small to trip over: only mentioned when you ask "what's around me?"
SMALL_OBJECTS = {
    "cup", "bottle", "cell phone", "remote", "mouse", "fork", "knife", "spoon", "toothbrush",
    "book", "scissors", "wine glass", "bowl", "banana", "apple", "orange", "keyboard", "clock",
    "vase", "tie", "sports ball", "donut", "sandwich", "hot dog", "pizza", "cake", "carrot",
    "broccoli", "hair drier", "teddy bear", "frisbee", "kite", "baseball glove", "handbag",
}
SPOKEN_NAMES = {
    "dining table": "table", "potted plant": "plant", "tv": "screen", "cell phone": "phone",
    "couch": "sofa", "motorcycle": "motorbike", "fire hydrant": "hydrant",
}
PLURALS = {"person": "people", "bus": "buses", "couch": "sofas", "bench": "benches",
           "knife": "knives", "mouse": "mice", "glass": "glasses"}


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    hfov_deg: float = 70.0  # horizontal field of view; press K in the app to calibrate it


@dataclass
class ZoneConfig:
    """The 2 x 3 grid: HEAD height (upper band) and GROUND/body (lower band) x left/middle/right."""
    upper_band: tuple = (0.08, 0.42)   # fraction of image height
    lower_band: tuple = (0.42, 0.88)
    blocked_m: float = 1.3             # anything nearer than this blocks a zone
    blocked_nearness: float = 0.8      # used instead, before the depth scale is known
    percentile: float = 90             # use the 90th-percentile nearness in a zone (robust max)
    stable_frames: int = 3             # a zone must change for 3 frames before we believe it


@dataclass
class PlannerConfig:
    min_gap_s: float = 2.0         # at least this long between normal cues
    repeat_after_s: float = 8.0    # don't repeat the same object sooner than this ...
    closer_ratio: float = 0.75     # ... unless it is now 25% closer
    urgent_repeat_s: float = 15.0  # an urgent warning about something NOT getting closer repeats this slowly
    urgent_m: float = 1.0          # nearer than this and in front of you -> urgent, interrupts
    urgent_angle_deg: float = 22.0
    approach_mps: float = 1.0      # a person/vehicle closing in faster than this -> warn
    announce_max_m: float = 6.0    # don't announce things further away than this
    clear_heartbeat_s: float = 12.0  # say "path clear" after this much silence
    min_weight: float = 0.35       # objects lighter than this are never announced while walking


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    zones: ZoneConfig = field(default_factory=ZoneConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    det_score: float = 0.40
    depth_width: int = 320
    det_threads: int = 6           # CPU threads for the detector ...
    depth_threads: int = 4         # ... and the depth network; they run at the same time
    voice: bool = True
    voice_rate: int = 1            # SAPI rate, -10 (slow) .. 10 (fast)
    sonar: bool = False
    mirror: bool = False           # do NOT mirror: left must mean the user's left
