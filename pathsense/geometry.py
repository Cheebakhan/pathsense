"""Turning pixels into metres and directions.

1. Pinhole camera model. A camera with focal length f (in pixels) sees an object of real height H
   at distance Z as h = f * H / Z pixels tall, so      Z = f * H / h.
   f comes from the field of view:                      f = (image_width / 2) / tan(FOV / 2).

2. Scale recovery for the depth map. MiDaS gives inverse depth v with an unknown scale s:
   1 / Z = s * v. For each object whose distance we know from (1), s = (1 / Z) / v.
   We average s over objects and time, and then *every pixel* of the depth map has a distance in
   metres, including obstacles the detector has no name for (walls, poles, doors).
"""
import math
from collections import deque

import numpy as np

from . import config as C


class CameraModel:
    def __init__(self, width: int, height: int, hfov_deg: float):
        self.width, self.height = width, height
        self.set_fov(hfov_deg)

    def set_fov(self, hfov_deg: float):
        self.hfov_deg = float(hfov_deg)
        self.focal_px = (self.width / 2) / math.tan(math.radians(hfov_deg) / 2)

    def resize(self, width: int, height: int):
        if (width, height) != (self.width, self.height):
            self.width, self.height = width, height
            self.set_fov(self.hfov_deg)

    def angle_of(self, x_px: float) -> float:
        """Horizontal angle of a pixel column from straight ahead (negative = left)."""
        return math.degrees(math.atan((x_px - self.width / 2) / self.focal_px))

    def calibrate(self, pixel_height: float, real_height_m: float, true_distance_m: float):
        """You stand at a known distance; we solve f = h * Z / H and the matching field of view."""
        self.focal_px = pixel_height * true_distance_m / real_height_m
        self.hfov_deg = math.degrees(2 * math.atan((self.width / 2) / self.focal_px))
        return self.hfov_deg


def direction_words(angle_deg: float) -> str:
    a = angle_deg
    if abs(a) < 8:
        return "ahead"
    side = "left" if a < 0 else "right"
    return f"slightly {side}" if abs(a) < 22 else f"on your {side}"


def clock_position(angle_deg: float) -> int:
    """12 o'clock = straight ahead, each hour = 30 degrees (used by mobility trainers)."""
    hour = round(angle_deg / 30.0) % 12
    return 12 if hour == 0 else hour


def distance_words(d: float) -> str:
    if d is None:
        return ""
    if d < 1.0:
        return "very close"
    if d < 3.0:
        return f"{round(d * 2) / 2:g} metres"
    return f"{round(d):g} metres"


def box_truncated(box, width: int, height: int, margin: int = 3) -> bool:
    """True if the box touches the top or bottom edge: the object is cut off, so its pixel
    height is too small and the pinhole distance would be wrong."""
    return box[1] <= margin or box[3] >= height - margin


class DistanceEstimator:
    """1/Z = a * v + b   (v = MiDaS inverse depth, Z = metres).
    - Before any known object is seen: a = prior scale, b = 0 (a rough default measured on a real
      scene with ground truth; see tools/depth_eval.py).
    - One reference distance (or all at similar depth): fit the scale a only (b = 0).
    - References at clearly different depths: fit both a and b by least squares, which cut the
      median error from 19% to 8% on the Middlebury test scene.
    References older than `window_s` are forgotten, because MiDaS's scale drifts as the view changes."""

    def __init__(self, camera: CameraModel, prior_scale: float = 7.5e-4, window_s: float = 4.0):
        self.camera = camera
        self.prior_scale = prior_scale
        self.window_s = window_s
        self.samples = deque(maxlen=120)   # (time, v, 1/Z)
        self.a, self.b = prior_scale, 0.0
        self.known = False                 # True once fitted from real references
        self.mode = "prior"

    def reset(self):
        self.samples.clear()
        self.a, self.b, self.known, self.mode = self.prior_scale, 0.0, False, "prior"

    @property
    def scale(self):
        return self.a if self.known else None

    def metres(self, inv_depth_value: float):
        if self.a is None or inv_depth_value <= 0:
            return None
        y = self.a * inv_depth_value + self.b
        return 30.0 if y <= 1.0 / 30.0 else float(np.clip(1.0 / y, 0.2, 30.0))

    def _refit(self, t: float):
        while self.samples and t - self.samples[0][0] > self.window_s:
            self.samples.popleft()
        if not self.samples:
            return
        v = np.array([s[1] for s in self.samples])
        y = np.array([s[2] for s in self.samples])
        a, b, mode = float(np.median(y / v)), 0.0, "scale"
        if len(v) >= 8 and np.percentile(v, 90) > 1.6 * np.percentile(v, 10):
            fa, fb = np.polyfit(v, y, 1)
            if fa > 0 and fa * v.min() + fb > 0:
                a, b, mode = float(fa), float(fb), "scale+shift"
        self.a, self.b, self.known, self.mode = a, b, True, mode

    def size_distance(self, det, width: int, height: int):
        """Pinhole distance from the object's known size, or None if we can't trust it."""
        z, upper = self.size_estimate(det, width, height)
        return None if upper else z

    def size_estimate(self, det, width: int, height: int):
        """Returns (distance, is_upper_bound).
        If the object is cut off by the image edge, we only see part of it, so its visible size is
        SMALLER than its real size and f*H/h over-estimates the distance. That number is still
        useful: the object can be no further away than that (an upper bound). This matters most
        when you are about to walk into something and it fills the whole view."""
        x1, y1, x2, y2 = det.box
        h, w = y2 - y1, x2 - x1
        f = self.camera.focal_px
        if h < 24 or w < 8:
            return None, False
        cut_vertical = box_truncated(det.box, width, height)
        cut_sides = x1 <= 3 or x2 >= width - 3
        if det.name == "person":
            if h / max(w, 1) >= 2.0 and not cut_vertical:
                return f * C.KNOWN_HEIGHTS["person"] / h, False   # whole body visible
            return f * C.PERSON_WIDTH_M / w, cut_sides           # upper body: use shoulder width
        real = C.KNOWN_HEIGHTS.get(det.name)
        if real is None:
            return None, False
        return f * real / h, cut_vertical

    def update(self, dets, inv_depth: np.ndarray, nearness: np.ndarray, frame_shape, t: float = 0.0):
        H, W = frame_shape[:2]
        self.camera.resize(W, H)
        dh, dw = inv_depth.shape
        sx, sy = dw / W, dh / H
        samples = []
        for d in dets:
            x1, y1, x2, y2 = d.box
            # sample the middle half of the box, where the object itself (not background) is
            cx1, cx2 = x1 + 0.25 * (x2 - x1), x2 - 0.25 * (x2 - x1)
            cy1, cy2 = y1 + 0.25 * (y2 - y1), y2 - 0.25 * (y2 - y1)
            c1, c2 = int(cx1 * sx), max(int(cx2 * sx), int(cx1 * sx) + 1)
            r1, r2 = int(cy1 * sy), max(int(cy2 * sy), int(cy1 * sy) + 1)
            v = float(np.median(inv_depth[r1:r2, c1:c2]))
            d.nearness = float(np.median(nearness[r1:r2, c1:c2]))
            d.angle_deg = self.camera.angle_of((x1 + x2) / 2)
            d.extra["inv_depth"] = v
            z, upper = self.size_estimate(d, W, H)
            if z is not None and not upper:
                d.distance_m, d.distance_source = float(np.clip(z, 0.3, 30.0)), "size"
                if d.score > 0.5 and v > 0:
                    samples.append((t, v, 1.0 / z))
            elif z is not None:
                d.extra["max_distance"] = float(z)
        self.samples.extend(samples)
        self._refit(t)
        for d in dets:
            if d.distance_m is None:
                z = self.metres(d.extra["inv_depth"])
                if z is not None:
                    d.distance_m, d.distance_source = z, "depth" if self.known else "rough depth"
                cap = d.extra.get("max_distance")
                if cap is not None and (d.distance_m is None or cap < d.distance_m):
                    d.distance_m, d.distance_source = float(np.clip(cap, 0.3, 30.0)), "size limit"
        return dets
