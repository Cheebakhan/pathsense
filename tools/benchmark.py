"""Speed test of the full PathSense pipeline on this laptop (for the report / viva).
Runs every stage on 1280x720 frames many times and reports median and 95th-percentile times.
    python tools/benchmark.py            -> results/benchmark.md
"""
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pathsense import config as C  # noqa: E402
from pathsense.app import PathSense  # noqa: E402
from pathsense.config import AppConfig  # noqa: E402


def cpu_name():
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or platform.processor()
    except Exception:
        return platform.processor()


def main(runs: int = 40):
    images = sorted((ROOT / "tests" / "images").glob("*.jpg")) + sorted((ROOT / "tests" / "images").glob("*room*.png"))
    frames = [cv2.resize(cv2.imread(str(p)), (1280, 720)) for p in images]
    app = PathSense(AppConfig(), voice=False)
    for f in frames:            # warm-up: the first runs are slower (memory allocation, caches)
        app.process(f, 0.0)
    rows = {"det_ms": [], "depth_ms": [], "plan_ms": [], "total_ms": []}
    t = 0.0
    for i in range(runs):
        t += 0.1
        res = app.process(frames[i % len(frames)], t)
        for k in rows:
            rows[k].append(res.timings[k])
    labels = {"det_ms": "Object detection (YOLOX-s, 640x640)", "depth_ms": "Depth estimation (MiDaS small, 256x256)",
              "plan_ms": "Distances + tracking + zones + cue planner", "total_ms": "Whole frame (both networks in parallel)"}
    lines = [
        "# PathSense speed on this laptop",
        "",
        f"CPU: {cpu_name()}  |  ONNX Runtime CPU  |  {runs} frames at 1280x720",
        "",
        "| Stage | Median | 95th percentile |",
        "|---|---|---|",
    ]
    for k, v in rows.items():
        lines.append(f"| {labels[k]} | {np.median(v):.0f} ms | {np.percentile(v, 95):.0f} ms |")
    med = np.median(rows["total_ms"])
    lines += ["", f"Throughput: about **{1000 / med:.1f} frames per second**; each spoken cue is decided "
                  f"about **{med:.0f} ms** after the frame is captured (target: under 300 ms)."]
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
