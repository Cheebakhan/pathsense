"""Downloads the two neural-network models PathSense uses (one time) into pathsense/models/.

  yolox_s.onnx      34 MB  object detector (80 everyday object classes)  - Megvii, official YOLOX release
  midas_small.onnx  64 MB  monocular depth estimator                       - Intel ISL, official MiDaS release
"""
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
FILES = {
    "yolox_s.onnx": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
    "midas_small.onnx": "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx",
}


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = MODELS / name
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"Already present: {name}")
            continue
        print(f"Downloading {name} from {url}")
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
        print(f"  saved {dest.stat().st_size / 1e6:.1f} MB")
    print("Models ready in", MODELS)


if __name__ == "__main__":
    sys.exit(main())
