"""Monocular depth estimation with MiDaS v2.1 small (Intel ISL), run on ONNX Runtime.

One ordinary camera cannot measure distance directly, so a neural network *estimates* depth
from cues people also use: perspective, object size, texture, shading, what is in front of what.
MiDaS outputs RELATIVE INVERSE depth: a bigger value means closer, but with an unknown scale.
geometry.py recovers the missing scale using objects of known size (e.g. a person is ~1.7 m).
"""
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DepthEstimator:
    def __init__(self, model_path: Path, out_width: int = 320, threads: int = 0):
        import onnxruntime as ort

        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} missing - run: python tools/download_models.py")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.size = (h if isinstance(h, int) else 256, w if isinstance(w, int) else 256)
        self.out_width = out_width

    def estimate(self, img_bgr: np.ndarray) -> np.ndarray:
        """Returns the inverse-depth map resized to the frame's aspect ratio (out_width wide)."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = cv2.resize(rgb, (self.size[1], self.size[0]), interpolation=cv2.INTER_AREA)
        x = (x - MEAN) / STD
        blob = x.transpose(2, 0, 1)[None].astype(np.float32)
        inv_depth = self.session.run(None, {self.input_name: blob})[0].reshape(self.size)
        h, w = img_bgr.shape[:2]
        out_h = max(1, int(round(self.out_width * h / w)))
        inv_depth = cv2.resize(inv_depth, (self.out_width, out_h), interpolation=cv2.INTER_CUBIC)
        return np.maximum(inv_depth, 1e-6)


class NearnessNormalizer:
    """Maps inverse depth to a 0..1 'nearness' for display and thresholds.
    Uses slowly-updated percentiles so the colours don't flicker from frame to frame."""

    def __init__(self, smoothing: float = 0.85):
        self.lo = None
        self.hi = None
        self.a = smoothing

    def __call__(self, inv_depth: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(inv_depth, [2, 98])
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            self.lo = self.a * self.lo + (1 - self.a) * lo
            self.hi = self.a * self.hi + (1 - self.a) * hi
        return np.clip((inv_depth - self.lo) / max(self.hi - self.lo, 1e-6), 0.0, 1.0)
