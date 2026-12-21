"""Experiment: how accurate is the depth network? (for the report / viva)

Uses the Middlebury 2014 'Motorcycle' stereo scene that ships with scikit-image. Its disparity
map was measured with structured light, so it gives true depth for every pixel:
        Z = f * B / (disparity + doffs)        (f focal length px, B baseline m)
We compare MiDaS's inverse depth v against the truth in three ways:
  1. Spearman rank correlation of v with 1/Z   (does it put things in the right ORDER?)
  2. scale-only fit   1/Z = a*v                (one known object, like PathSense at start)
  3. scale+shift fit  1/Z = a*v + b            (several known objects at different distances)
Writes results/depth_eval.md and results/depth_eval.png.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pathsense import config as C  # noqa: E402
from pathsense.depth import DepthEstimator  # noqa: E402

# Middlebury 2014 Motorcycle calibration at full resolution (2964 px wide)
FULL_W, FOCAL, BASELINE_M, DOFFS = 2964.0, 3979.911, 0.193001, 124.343


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def colour(depth, lo, hi):
    n = np.clip((depth - lo) / (hi - lo), 0, 1)
    return cv2.applyColorMap((255 * (1 - n)).astype(np.uint8), cv2.COLORMAP_INFERNO)


def main():
    from skimage import data

    left, _, disp = data.stereo_motorcycle()
    h, w = disp.shape
    s = w / FULL_W
    valid = np.isfinite(disp) & (disp > 0)
    Z = np.full(disp.shape, np.nan)
    Z[valid] = FOCAL * s * BASELINE_M / (disp[valid] + DOFFS * s)

    bgr = cv2.cvtColor(left, cv2.COLOR_RGB2BGR)
    v = DepthEstimator(C.DEPTH_MODEL, out_width=w).estimate(bgr)
    v = cv2.resize(v, (w, h))

    z, vv = Z[valid], v[valid]
    rho = spearman(vv, 1 / z)
    a1 = float(np.median((1 / z) / vv))
    z1 = 1 / (a1 * vv)
    a2, b2 = np.polyfit(vv, 1 / z, 1)
    z2 = 1 / np.clip(a2 * vv + b2, 1e-6, None)
    err1, err2 = np.abs(z1 - z) / z, np.abs(z2 - z) / z

    lines = [
        "# Depth accuracy: MiDaS v2.1 small vs ground truth",
        "",
        f"Scene: Middlebury 2014 'Motorcycle' ({w}x{h}), {valid.sum():,} pixels with true depth "
        f"({np.nanmin(Z):.2f} to {np.nanmax(Z):.2f} m).",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Rank correlation (Spearman) of predicted vs true inverse depth | **{rho:.2f}** |",
        f"| Median distance error, scale-only fit (1 known object) | **{100 * np.median(err1):.1f}%** |",
        f"| Median distance error, scale + shift fit (objects at several distances) | **{100 * np.median(err2):.1f}%** |",
        f"| Pixels within 10% of true distance (scale + shift) | {100 * np.mean(err2 < 0.10):.0f}% |",
        f"| Pixels within 25% of true distance (scale + shift) | {100 * np.mean(err2 < 0.25):.0f}% |",
        "",
        f"Fitted scale a = {a1:.2e} (used as PathSense's default before it sees any known object).",
    ]

    # Size-based (pinhole) distance check on the detected motorbike, using the true focal length
    from pathsense.detector import ObjectDetector
    from pathsense.geometry import CameraModel, DistanceEstimator

    hfov = float(np.degrees(2 * np.arctan((w / 2) / (FOCAL * s))))
    cam = CameraModel(w, h, hfov)
    dets = [d for d in ObjectDetector(C.DETECTOR_MODEL).detect(bgr) if d.name == "motorcycle"]
    if dets:
        d = max(dets, key=lambda d: d.score)
        est = DistanceEstimator(cam).size_distance(d, w, h)
        x1, y1, x2, y2 = d.box.astype(int)
        core = Z[y1 + (y2 - y1) // 4:y2 - (y2 - y1) // 4, x1 + (x2 - x1) // 4:x2 - (x2 - x1) // 4]
        truth = float(np.nanmedian(core))
        lines += [
            "",
            "## Distance from known object size (pinhole model)",
            "",
            f"Motorbike detected ({d.score:.2f}); camera field of view {hfov:.1f} deg; assumed real height "
            f"{C.KNOWN_HEIGHTS['motorcycle']:.2f} m.",
            "",
            "| | Distance |",
            "|---|---|",
            f"| PathSense estimate (size) | {est:.2f} m |",
            f"| Ground truth (median over the object) | {truth:.2f} m |",
            f"| Error | {100 * abs(est - truth) / truth:.0f}% |",
            "",
            f"With the wrong field of view (70 deg instead of {hfov:.0f}) the same estimate would be "
            f"{est * np.tan(np.radians(hfov / 2)) / np.tan(np.radians(35)):.2f} m: calibrating the camera (key K) matters.",
        ]
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "depth_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lo, hi = np.nanpercentile(Z, 2), np.nanpercentile(Z, 98)
    gt = colour(np.nan_to_num(Z, nan=hi), lo, hi)
    gt[~valid] = (40, 40, 40)
    pred = colour(1 / np.clip(a2 * v + b2, 1e-6, None), lo, hi)
    tiles = [bgr, gt, pred]
    for tile, label in zip(tiles, ["camera image", "true depth (structured light)", "MiDaS estimate (after fit)"]):
        cv2.putText(tile, label, (10, 28), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(C.RESULTS_DIR / "depth_eval.png"), np.hstack(tiles))
    print("\n".join(lines))
    print("\nSaved", C.RESULTS_DIR / "depth_eval.md", "and depth_eval.png")


if __name__ == "__main__":
    main()
