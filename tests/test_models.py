"""Integration tests on real photos with the real neural networks (skipped if models are missing)."""
from pathlib import Path

import cv2
import pytest

from pathsense import config as C

IMAGES = Path(__file__).parent / "images"
needs_models = pytest.mark.skipif(not (C.DETECTOR_MODEL.exists() and C.DEPTH_MODEL.exists()),
                                  reason="run tools/download_models.py first")


@needs_models
@pytest.mark.parametrize("image,expected", [("astronaut.jpg", "person"), ("chelsea.jpg", "cat"),
                                            ("coffee.jpg", "cup"), ("motorcycle_room.png", "motorcycle")])
def test_detector_finds_the_main_object(image, expected):
    from pathsense.detector import ObjectDetector

    dets = ObjectDetector(C.DETECTOR_MODEL).detect(cv2.imread(str(IMAGES / image)))
    assert expected in [d.name for d in dets if d.score > 0.6]


@needs_models
def test_depth_puts_the_motorbike_in_front_of_the_back_wall():
    from pathsense.depth import DepthEstimator

    img = cv2.imread(str(IMAGES / "motorcycle_room.png"))
    v = DepthEstimator(C.DEPTH_MODEL).estimate(img)
    h, w = v.shape
    bike = v[int(0.55 * h):int(0.75 * h), int(0.35 * w):int(0.65 * w)].mean()
    wall = v[:int(0.1 * h), :].mean()
    assert bike > wall          # inverse depth: bigger = nearer


def test_reads_exit_sign():
    from pathsense.reader import TextReader, text_phrase

    items = TextReader().read(cv2.imread(str(IMAGES / "exit_sign.png")))
    assert text_phrase(items) == "The text says: EXIT"


@needs_models
def test_whole_app_runs_on_a_video(tmp_path):
    from pathsense.app import PathSense
    from pathsense.config import AppConfig

    video = Path(__file__).parent / "videos" / "approach.mp4"
    if not video.exists():
        pytest.skip("run tools/make_test_video.py first")
    app = PathSense(AppConfig(), voice=False)
    n = app.run(str(video), headless=True, max_frames=25, record=str(tmp_path / "out.mp4"), video=True)
    assert n == 25
    assert (tmp_path / "out.mp4").stat().st_size > 10_000
    spoken = [text for _, text, _, _ in app.speaker.log]
    assert any("Motorbike" in t for t in spoken)
