"""A small IoU tracker: gives each object an ID that stays the same from frame to frame.

The cue planner needs this to (a) not repeat the same chair every second and (b) notice when
something is coming towards you (its distance falling over time).
IoU (Intersection over Union) = overlap area / combined area of two boxes, 0..1.
"""
from collections import deque

import numpy as np


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / area) if area > 0 else 0.0


class Track:
    def __init__(self, tid: int, det, t: float):
        self.id, self.cls, self.box = tid, det.cls, det.box
        self.missed = 0
        self.history = deque(maxlen=30)   # (time, distance)
        self.add(det, t)

    def add(self, det, t):
        self.box = det.box
        self.missed = 0
        if det.distance_m is not None:
            self.history.append((t, det.distance_m))

    def approach_speed(self, window_s: float = 1.2) -> float:
        """Metres per second towards the camera (positive = getting closer), by a line fit."""
        if len(self.history) < 4:
            return 0.0
        t_last = self.history[-1][0]
        pts = [(t, d) for t, d in self.history if t_last - t <= window_s]
        if len(pts) < 4 or pts[-1][0] - pts[0][0] < 0.4:
            return 0.0
        ts, ds = np.array(pts).T
        slope = np.polyfit(ts - ts[0], ds, 1)[0]
        return float(-slope)


class IouTracker:
    def __init__(self, iou_thr: float = 0.3, max_missed: int = 10):
        self.iou_thr, self.max_missed = iou_thr, max_missed
        self.tracks = {}
        self._next = 1

    def update(self, dets, t: float):
        unmatched = set(self.tracks)
        pairs = []
        for di, d in enumerate(dets):
            for tid in self.tracks:
                if self.tracks[tid].cls == d.cls:
                    o = iou(d.box, self.tracks[tid].box)
                    if o >= self.iou_thr:
                        pairs.append((o, di, tid))
        used = set()
        for o, di, tid in sorted(pairs, reverse=True):     # greedy: best overlaps first
            if di in used or tid not in unmatched:
                continue
            dets[di].track_id = tid
            self.tracks[tid].add(dets[di], t)
            used.add(di)
            unmatched.discard(tid)
        for di, d in enumerate(dets):
            if di not in used:
                d.track_id = self._next
                self.tracks[self._next] = Track(self._next, d, t)
                self._next += 1
        for tid in list(unmatched):
            self.tracks[tid].missed += 1
            if self.tracks[tid].missed > self.max_missed:
                del self.tracks[tid]
        for d in dets:
            d.extra["approach_mps"] = self.tracks[d.track_id].approach_speed()
        return dets
