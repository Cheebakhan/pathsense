"""The 2 x 3 obstacle grid and the walking instruction.

The depth map is cut into 6 zones:

        LEFT        MIDDLE       RIGHT
      +-----------+-----------+-----------+
HEAD  |  head-L   |  head-M   |  head-R   |   <- things a white cane can't feel
      +-----------+-----------+-----------+      (branches, open cupboard doors, shelves)
BODY  |  body-L   |  body-M   |  body-R   |   <- things in your walking path
      +-----------+-----------+-----------+

For each zone we take the 90th-percentile nearness (a robust "closest point" that ignores a few
noisy pixels), turn it into metres with the recovered depth scale, and call the zone BLOCKED if
it is nearer than ZoneConfig.blocked_m. Detected objects also block the zones they overlap.
A zone has to change for a few frames in a row before we believe it (hysteresis), so the
instruction does not flicker.
"""
from dataclasses import dataclass

import numpy as np

from . import config as C
from .config import ZoneConfig

ROWS = ("HEAD", "BODY")
COLS = ("L", "M", "R")


@dataclass
class ZoneState:
    distance: np.ndarray        # (2, 3) metres, nan if unknown
    nearness: np.ndarray        # (2, 3) 0..1
    blocked: np.ndarray         # (2, 3) bool (after hysteresis)
    instruction: str            # what to do, e.g. "Clear ahead", "Bear left"
    heading: str                # "ahead", "left", "right", "stop"
    nearest_ahead_m: float = None


class ZoneAnalyzer:
    def __init__(self, cfg: ZoneConfig = None):
        self.cfg = cfg or ZoneConfig()
        self.blocked = np.zeros((2, 3), dtype=bool)
        self._disagree = np.zeros((2, 3), dtype=int)

    def _bands(self, h):
        return [(int(b[0] * h), max(int(b[1] * h), int(b[0] * h) + 1))
                for b in (self.cfg.upper_band, self.cfg.lower_band)]

    def measure(self, inv_depth, nearness, dets, dist_est, frame_shape):
        """Raw (no hysteresis) distance, nearness and blocked flag for each zone."""
        cfg = self.cfg
        h, w = nearness.shape
        dist = np.full((2, 3), np.nan)
        near = np.zeros((2, 3))
        blocked = np.zeros((2, 3), dtype=bool)
        for r, (r1, r2) in enumerate(self._bands(h)):
            for c in range(3):
                c1, c2 = c * w // 3, (c + 1) * w // 3
                near[r, c] = np.percentile(nearness[r1:r2, c1:c2], cfg.percentile)
                m = dist_est.metres(float(np.percentile(inv_depth[r1:r2, c1:c2], cfg.percentile)))
                if m is not None:
                    dist[r, c] = m
                    blocked[r, c] = m < cfg.blocked_m
                else:
                    blocked[r, c] = near[r, c] > cfg.blocked_nearness
        # named objects that are close also block the zones they cover
        H, W = frame_shape[:2]
        bands_px = [(b[0] * H, b[1] * H) for b in (cfg.upper_band, cfg.lower_band)]
        for d in dets:
            if d.distance_m is None or d.distance_m >= cfg.blocked_m or d.name in C.SMALL_OBJECTS:
                continue
            x1, y1, x2, y2 = d.box
            for r, (b1, b2) in enumerate(bands_px):
                if y2 < b1 or y1 > b2:
                    continue
                for c in range(3):
                    if x2 >= c * W / 3 and x1 <= (c + 1) * W / 3:
                        blocked[r, c] = True
                        dist[r, c] = np.nanmin([dist[r, c], d.distance_m])
        return dist, near, blocked

    def update(self, inv_depth, nearness, dets, dist_est, frame_shape) -> ZoneState:
        dist, near, raw = self.measure(inv_depth, nearness, dets, dist_est, frame_shape)
        # hysteresis
        changed = raw != self.blocked
        self._disagree = np.where(changed, self._disagree + 1, 0)
        flip = self._disagree >= self.cfg.stable_frames
        self.blocked = np.where(flip, raw, self.blocked)
        self._disagree[flip] = 0
        instruction, heading = self.decide(self.blocked, dist)
        mid = dist[:, 1]
        nearest = float(np.nanmin(mid)) if np.any(~np.isnan(mid)) else None
        return ZoneState(dist, near, self.blocked.copy(), instruction, heading, nearest)

    @staticmethod
    def decide(blocked, dist):
        head_m, body_m = blocked[0, 1], blocked[1, 1]
        if not head_m and not body_m:
            return "Clear ahead", "ahead"
        left_free = not blocked[1, 0] and not blocked[0, 0]
        right_free = not blocked[1, 2] and not blocked[0, 2]
        if left_free and right_free:
            # go to the side with more room (the farther one)
            dl = np.nan_to_num(np.nanmin(dist[:, 0]) if np.any(~np.isnan(dist[:, 0])) else 0, nan=0)
            dr = np.nan_to_num(np.nanmin(dist[:, 2]) if np.any(~np.isnan(dist[:, 2])) else 0, nan=0)
            side = "left" if dl >= dr else "right"
        elif left_free:
            side = "left"
        elif right_free:
            side = "right"
        else:
            return ("Head-height obstacle, stop" if head_m and not body_m else "Path blocked, stop"), "stop"
        if head_m and not body_m:
            return f"Head-height obstacle, bear {side}", side
        return f"Obstacle ahead, bear {side}", side
