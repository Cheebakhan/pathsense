"""The reasoning layer: out of everything the camera sees, what should the user hear NEXT?

Talking about every object every frame would be useless noise. So each frame we build a list
of candidate cues, give each a priority, and speak at most one, following these rules:

  1. URGENT cues (something within ~1 m in front of you, or at head height) are spoken at once
     and interrupt whatever is being said, except another warning: cutting a warning off after
     a fraction of a second leaves only a confusing fragment, so the next warning waits until it
     has finished, and is spoken then only if it still applies.
  2. Otherwise, wait until the voice is free and at least `min_gap_s` has passed.
  3. Pick the highest-priority candidate that has not been said recently. The same object is
     not repeated for `repeat_after_s` seconds, unless it is now clearly closer.
  4. When nothing needs saying for a while, a short "Path clear" reassures the user.

Danger score of an object = class weight x proximity x centrality x approach:
  class weight : a car matters more than a chair, a chair more than a cup (config.CLASS_WEIGHT)
  proximity    : 2 / distance  (closer = more dangerous)
  centrality   : 1.0 straight ahead, 0.7 slightly to the side, 0.4 far to the side
  approach     : bigger if the object is moving towards you
"""
import math
from dataclasses import dataclass

from . import config as C
from .config import PlannerConfig
from .geometry import clock_position, direction_words, distance_words


@dataclass
class Cue:
    text: str
    priority: float
    urgent: bool
    key: str           # identifies "the same thing", for repeat suppression
    reason: str        # shown on screen: why this cue was chosen
    distance: float = None


def spoken_name(det) -> str:
    return C.SPOKEN_NAMES.get(det.name, det.name)


def danger_score(det) -> float:
    w = C.CLASS_WEIGHT.get(det.name, C.DEFAULT_WEIGHT)
    if det.distance_m is not None:
        proximity = min(2.0 / max(det.distance_m, 0.3), 4.0)
    else:
        proximity = 2.0 * det.nearness
    a = abs(det.angle_deg)
    centrality = 1.0 if a < 10 else 0.7 if a < 22 else 0.4
    approach = 1.0 + 0.5 * min(max(det.extra.get("approach_mps", 0.0), 0.0), 2.0)
    return w * proximity * centrality * approach


class CuePlanner:
    def __init__(self, cfg: PlannerConfig = None, direction_style: str = "words"):
        self.cfg = cfg or PlannerConfig()
        self.direction_style = direction_style
        self.memory = {}          # key -> (time said, distance then)
        self.last_cue_t = -1e9
        self.last_heading = "ahead"

    def where(self, angle_deg: float) -> str:
        if self.direction_style == "clock":
            return f"at {clock_position(angle_deg)} o'clock"
        return direction_words(angle_deg)

    def _recently_said(self, key: str, t: float, distance=None, repeat_s=None) -> bool:
        if key not in self.memory:
            return False
        t0, d0 = self.memory[key]
        if t - t0 >= (repeat_s if repeat_s is not None else self.cfg.repeat_after_s):
            return False
        if distance is not None and d0 is not None and distance < d0 * self.cfg.closer_ratio:
            return False   # it got clearly closer: worth saying again
        return True

    def candidates(self, dets, zones, t):
        cfg = self.cfg
        out = []
        for d in dets:
            w = C.CLASS_WEIGHT.get(d.name, C.DEFAULT_WEIGHT)
            if d.name in C.SMALL_OBJECTS or w < cfg.min_weight:
                continue
            d.danger = danger_score(d)
            name, dist, ang = spoken_name(d), d.distance_m, d.angle_deg
            key = f"obj{d.track_id}"
            if dist is not None and dist < cfg.urgent_m and abs(ang) < cfg.urgent_angle_deg:
                text = (f"Stop. {name.capitalize()} right in front." if abs(ang) < 8
                        else f"Careful. {name.capitalize()} very close, {self.where(ang)}.")
                out.append(Cue(text, 100 + d.danger, True, key + "u", "very close and in your path", dist))
                continue
            approach = d.extra.get("approach_mps", 0.0)
            if d.name in C.MOVING_CLASSES and dist is not None and dist < 4 and approach > cfg.approach_mps:
                out.append(Cue(f"{name.capitalize()} getting closer, {self.where(ang)}.",
                               80 + d.danger, False, key + "a",
                               f"approaching at {approach:.1f} m/s", dist))
            if dist is None or dist <= cfg.announce_max_m:
                where = self.where(ang)
                text = f"{name.capitalize()}, {distance_words(dist)}, {where}." if dist is not None \
                    else f"{name.capitalize()}, {where}."
                out.append(Cue(text.replace(", ,", ","), 40 + 10 * d.danger, False, key,
                               f"danger score {d.danger:.2f}", dist))
        # head-height obstacle straight ahead: urgent (a cane would miss it)
        hd = float(zones.distance[0, 1])
        known = not math.isnan(hd)
        if zones.blocked[0, 1] and not zones.blocked[1, 1]:
            close = known and hd < cfg.urgent_m + 0.3
            out.append(Cue("Watch your head. Obstacle at head height ahead.", 95, close,
                           "head", "head-height zone blocked", hd if known else None))
        # walking instruction changed
        if zones.heading != self.last_heading:
            if zones.heading == "ahead":
                out.append(Cue("Path clear.", 60, False, "path-clear", "path became clear"))
            else:
                out.append(Cue(zones.instruction + ".", 70, zones.heading == "stop",
                               "path-" + zones.heading, "middle zone blocked"))
        # reassurance after a long silence
        if zones.heading == "ahead" and t - self.last_cue_t > cfg.clear_heartbeat_s:
            out.append(Cue("Path clear ahead.", 10, False, "heartbeat", "long silence"))
        return out

    def update(self, dets, zones, t: float, speaking: bool, warning_speaking: bool = False):
        """Returns the Cue to speak now, or None.
        speaking: the voice is busy. warning_speaking: what it is saying is an urgent warning."""
        cands = self.candidates(dets, zones, t)
        path_cands = [c for c in cands if c.key.startswith("path")]
        if path_cands and all(self._recently_said(c.key, t) for c in path_cands):
            self.last_heading = zones.heading   # told the user this a moment ago: don't repeat
        chosen = None
        def stale(c):   # True if this cue was said too recently to repeat
            return self._recently_said(c.key, t, c.distance,
                                       self.cfg.urgent_repeat_s if c.urgent else None)

        urgent = [c for c in cands if c.urgent and not stale(c)]
        if urgent:
            if not warning_speaking:   # never cut off a warning that is still being spoken
                chosen = max(urgent, key=lambda c: c.priority)
        elif not speaking and t - self.last_cue_t >= self.cfg.min_gap_s:
            fresh = [c for c in cands if not stale(c)]
            if fresh:
                chosen = max(fresh, key=lambda c: c.priority)
        if chosen is not None and chosen.key.startswith("path"):
            self.last_heading = zones.heading   # the path change counts as told once it is spoken
        if chosen is not None:
            self.memory[chosen.key] = (t, chosen.distance)
            self.last_cue_t = t
        return chosen
