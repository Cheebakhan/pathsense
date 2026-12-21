"""Fast tests of the maths and decision logic (no neural networks needed)."""
import math

import numpy as np
import pytest

from pathsense.colours import colour_phrase
from pathsense.config import PlannerConfig, ZoneConfig
from pathsense.detector import COCO_CLASSES, Detection, nms
from pathsense.geometry import (CameraModel, DistanceEstimator, clock_position, direction_words,
                                distance_words)
from pathsense.planner import CuePlanner
from pathsense.scene import describe_scene, plural
from pathsense.speech import Speaker
from pathsense.tracker import IouTracker
from pathsense.zones import ZoneAnalyzer, ZoneState


def det(name, box, score=0.9, dist=None, angle=0.0, tid=1):
    d = Detection(box=np.array(box, float), score=score, cls=COCO_CLASSES.index(name))
    d.distance_m, d.angle_deg, d.track_id = dist, angle, tid
    return d


def zones(blocked=None, heading="ahead", instruction="Clear ahead", dist=None):
    b = np.zeros((2, 3), bool) if blocked is None else np.array(blocked, bool)
    d = np.full((2, 3), np.nan) if dist is None else np.array(dist, float)
    return ZoneState(d, np.zeros((2, 3)), b, instruction, heading)


# ---------------------------------------------------------------- geometry
def test_focal_length_from_fov():
    cam = CameraModel(1280, 720, 90.0)
    assert cam.focal_px == pytest.approx(640.0)          # tan(45 deg) = 1
    assert cam.angle_of(640) == pytest.approx(0.0)
    assert cam.angle_of(1280) == pytest.approx(45.0)


def test_pinhole_distance_full_body_person():
    cam = CameraModel(1280, 720, 90.0)                  # f = 640 px
    est = DistanceEstimator(cam)
    person = det("person", [600, 100, 700, 372])         # 272 px tall, not cut off
    z, upper = est.size_estimate(person, 1280, 720)
    assert not upper
    assert z == pytest.approx(640 * 1.70 / 272)          # = 4.0 m


def test_cut_off_object_gives_upper_bound():
    cam = CameraModel(1280, 720, 90.0)
    est = DistanceEstimator(cam)
    chair = det("chair", [300, 200, 900, 719])           # touches the bottom edge
    z, upper = est.size_estimate(chair, 1280, 720)
    assert upper and z == pytest.approx(640 * 0.90 / 519)


def test_calibration_recovers_fov():
    cam = CameraModel(1280, 720, 70.0)
    fov = cam.calibrate(pixel_height=320, real_height_m=1.70, true_distance_m=2.0)
    assert cam.focal_px == pytest.approx(320 * 2.0 / 1.70)
    assert fov == pytest.approx(math.degrees(2 * math.atan(640 / cam.focal_px)))


def test_depth_scale_and_shift_fit():
    est = DistanceEstimator(CameraModel(1280, 720, 70.0))
    a, b = 8e-4, 0.05                                    # true relation 1/Z = a*v + b
    for i, v in enumerate(np.linspace(200, 900, 12)):
        est.samples.append((0.0, v, a * v + b))
    est._refit(0.0)
    assert est.mode == "scale+shift"
    assert est.metres(500) == pytest.approx(1 / (a * 500 + b), rel=1e-6)


def test_direction_and_clock_words():
    assert direction_words(0) == "ahead"
    assert direction_words(-15) == "slightly left"
    assert direction_words(40) == "on your right"
    assert clock_position(0) == 12 and clock_position(-30) == 11 and clock_position(60) == 2
    assert distance_words(0.6) == "very close" and distance_words(2.2) == "2 metres"


# ---------------------------------------------------------------- detector post-processing
def test_nms_removes_duplicates():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [300, 300, 400, 400]], float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.45)
    assert sorted(keep) == [0, 2]


# ---------------------------------------------------------------- tracker
def test_tracker_keeps_id_and_measures_approach():
    tr = IouTracker()
    ids = []
    for i in range(10):
        d = det("person", [500 - 5 * i, 100, 600 + 5 * i, 400], dist=4.0 - 0.15 * i)
        tr.update([d], t=i * 0.1)
        ids.append(d.track_id)
    assert len(set(ids)) == 1
    assert d.extra["approach_mps"] == pytest.approx(1.5, rel=0.05)   # 0.15 m per 0.1 s


# ---------------------------------------------------------------- zones
def test_zone_decisions():
    decide = ZoneAnalyzer.decide
    nan = np.full((2, 3), np.nan)
    assert decide(np.zeros((2, 3), bool), nan)[1] == "ahead"
    body_mid = np.array([[0, 0, 0], [0, 1, 0]], bool)
    dist = np.array([[3, 3, 1.5], [3, 0.8, 1.5]], float)
    assert decide(body_mid, dist) == ("Obstacle ahead, bear left", "left")   # left has more room
    head_only = np.array([[0, 1, 0], [0, 0, 0]], bool)
    assert decide(head_only, dist)[0].startswith("Head-height obstacle")
    assert decide(np.ones((2, 3), bool), dist)[1] == "stop"


def test_zone_hysteresis_needs_stable_frames():
    za = ZoneAnalyzer(ZoneConfig(stable_frames=3))
    raw = np.array([[0, 0, 0], [0, 1, 0]], bool)
    for _ in range(2):
        za._disagree = np.where(raw != za.blocked, za._disagree + 1, 0)
    assert not za.blocked[1, 1]          # 2 frames are not enough to believe it


# ---------------------------------------------------------------- planner (the reasoning layer)
def test_urgent_cue_for_close_obstacle_in_path():
    p = CuePlanner(PlannerConfig())
    cue = p.update([det("chair", [500, 300, 800, 700], dist=0.7, angle=2)], zones(), t=10.0, speaking=True)
    assert cue is not None and cue.urgent and cue.text.startswith("Stop. Chair")


def test_urgent_warning_about_a_still_person_does_not_nag():
    p = CuePlanner(PlannerConfig(urgent_repeat_s=15.0))
    still = det("person", [500, 100, 800, 700], dist=0.8, angle=0)
    assert p.update([still], zones(), t=0.0, speaking=False).urgent
    assert p.update([still], zones(), t=9.0, speaking=False) is None   # not repeated after 9 s
    closer = det("person", [450, 50, 850, 719], dist=0.5, angle=0)
    assert p.update([closer], zones(), t=10.0, speaking=False).text.startswith("Stop.")  # 37% closer: repeat
    assert p.update([closer], zones(), t=26.0, speaking=False).urgent                   # after 15 s: repeat


def test_a_warning_is_not_cut_off_by_the_next_warning():
    # Seen on real video: "Stop. Person right in front." then, one frame (0.125 s) later,
    # "Path blocked, stop." cut the first warning off after its first syllable.
    p = CuePlanner(PlannerConfig())
    person = det("person", [450, 50, 850, 719], dist=0.6, angle=0)
    blocked = zones([[0, 0, 0], [0, 1, 0]], "stop", "Path blocked, stop")
    first = p.update([person], blocked, t=0.0, speaking=False)
    assert first.urgent and first.text.startswith("Stop. Person")
    assert p.update([person], blocked, t=0.125, speaking=True, warning_speaking=True) is None
    second = p.update([person], blocked, t=2.0, speaking=False)   # first warning finished
    assert second.urgent and second.text == "Path blocked, stop."


def test_speaker_knows_when_a_warning_is_still_being_spoken():
    class FakeVoice:   # stands in for SAPI: busy from Speak() until `done` is set
        done = True

        def Speak(self, text, flags):
            self.done = False

        def WaitUntilDone(self, ms):
            return self.done

    sp = Speaker(enabled=True)
    sp.voice = FakeVoice()
    assert not sp.speaking and not sp.saying_warning
    sp.say("Stop. Chair right in front.", urgent=True, warning=True)
    assert sp.speaking and sp.saying_warning
    sp.say("I can see a chair.", urgent=True, reason="you asked: describe")   # an answer, not a warning
    assert sp.speaking and not sp.saying_warning
    sp.say("Careful. Chair very close, slightly left.", urgent=True, warning=True)
    sp.voice.done = True
    assert not sp.speaking and not sp.saying_warning


def test_waits_while_speaking_and_respects_gap():
    p = CuePlanner(PlannerConfig(min_gap_s=2.0))
    far = det("chair", [500, 300, 600, 400], dist=3.0, angle=0)
    assert p.update([far], zones(), t=10.0, speaking=True) is None      # voice busy, not urgent
    assert p.update([far], zones(), t=10.1, speaking=False).text == "Chair, 3 metres, ahead."
    assert p.update([far], zones(), t=11.0, speaking=False) is None      # too soon, and already said


def test_same_object_repeated_only_when_clearly_closer():
    p = CuePlanner(PlannerConfig(min_gap_s=0.0, repeat_after_s=8.0, closer_ratio=0.75))
    p.update([det("chair", [500, 300, 600, 400], dist=3.0)], zones(), t=0.0, speaking=False)
    assert p.update([det("chair", [500, 300, 600, 400], dist=2.8)], zones(), t=3.0, speaking=False) is None
    cue = p.update([det("chair", [500, 300, 600, 400], dist=2.0)], zones(), t=4.0, speaking=False)
    assert cue is not None and "2 metres" in cue.text


def test_small_objects_are_not_announced_while_walking():
    p = CuePlanner(PlannerConfig())
    cands = p.candidates([det("cup", [600, 300, 650, 350], dist=0.8)], zones(), t=5.0)
    assert not any("cup" in c.text.lower() for c in cands)


def test_only_moving_things_get_closer_warnings():
    p = CuePlanner(PlannerConfig())
    walker = det("person", [500, 100, 600, 400], dist=3.0)
    walker.extra["approach_mps"] = 1.5
    chair = det("chair", [100, 300, 200, 400], dist=3.0, tid=2)
    chair.extra["approach_mps"] = 1.5
    texts = [c.text for c in p.candidates([walker, chair], zones(), t=0.0)]
    assert any("Person getting closer" in t for t in texts)
    assert not any("Chair getting closer" in t for t in texts)


def test_path_change_is_announced_once():
    p = CuePlanner(PlannerConfig(min_gap_s=0.0))
    blocked = zones([[0, 0, 0], [0, 1, 0]], "left", "Obstacle ahead, bear left")
    assert p.update([], blocked, t=1.0, speaking=False).text == "Obstacle ahead, bear left."
    assert p.update([], blocked, t=1.5, speaking=False) is None


# ---------------------------------------------------------------- describe + colour
def test_scene_description():
    assert plural("person", 2) == "two people" and plural("apple", 1) == "an apple"
    dets = [det("person", [100, 100, 200, 400], dist=2.0, angle=-15),
            det("person", [700, 100, 800, 400], dist=4.0, tid=2),
            det("chair", [400, 300, 500, 450], dist=3.0, tid=3)]
    text = describe_scene(dets, zones())
    assert text.startswith("I can see two people and a chair.")
    assert "nearest is a person, 2 metres, slightly left" in text


def test_colour_naming():
    navy = np.full((300, 400, 3), (90, 40, 20), np.uint8)
    assert colour_phrase(navy) == "Plain. Mostly navy blue."
    stripes = np.full((300, 400, 3), 245, np.uint8)
    for x in range(0, 400, 20):
        stripes[:, x:x + 10] = (200, 110, 35)
    assert colour_phrase(stripes).startswith("Patterned.")
