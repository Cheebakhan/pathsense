"""Makes a test video that simulates walking towards an obstacle, by zooming into a real photo.
    python tools/make_test_video.py [image] [out.mp4]
Default: the Middlebury motorbike room -> tests/videos/approach.mp4 (10 s at 10 fps)."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "images" / "motorcycle_room.png"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tests" / "videos" / "approach.mp4"
    img = cv2.imread(str(src))
    if img is None:
        sys.exit(f"cannot read {src}")
    h, w = img.shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    size = (960, int(960 * h / w) // 2 * 2)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    frames = 100
    for i in range(frames):
        zoom = 1.0 * (3.2 ** (i / (frames - 1)))       # 1x -> 3.2x: the object looks 3.2x closer
        cw, ch = w / zoom, h / zoom
        cx, cy = w * 0.5, h * 0.55
        x0, y0 = int(np.clip(cx - cw / 2, 0, w - cw)), int(np.clip(cy - ch / 2, 0, h - ch))
        crop = img[y0:y0 + int(ch), x0:x0 + int(cw)]
        writer.write(cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR))
    writer.release()
    print("wrote", out)


if __name__ == "__main__":
    main()
