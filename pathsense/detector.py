"""Object detection with YOLOX-s (Megvii, 2021), run on Microsoft ONNX Runtime.

YOLOX is a one-stage, anchor-free detector trained on COCO (80 everyday object classes).
For a 640x640 input it predicts on three grids (strides 8, 16, 32 -> 80x80 + 40x40 + 20x20
= 8400 cells). Every cell outputs: box centre offset (2), box size (2, log scale),
objectness (1) and 80 class probabilities = 85 numbers.

Our post-processing:
  1. decode  : centre = (offset + cell) * stride,  size = exp(log_size) * stride
  2. score   : objectness x best class probability, keep scores above a threshold
  3. NMS     : Non-Maximum Suppression removes duplicate boxes for the same object
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)


@dataclass
class Detection:
    box: np.ndarray            # x1, y1, x2, y2 in frame pixels
    score: float
    cls: int
    track_id: int = -1         # filled in by the tracker
    distance_m: float = None   # filled in by geometry.py
    distance_source: str = ""  # "size", "depth" or ""
    nearness: float = 0.0      # 0 (far) .. 1 (very near), from the depth map
    angle_deg: float = 0.0     # horizontal angle from straight ahead (- left, + right)
    danger: float = 0.0        # filled in by the cue planner
    extra: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return COCO_CLASSES[self.cls]

    @property
    def centre(self):
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list:
    """Greedy Non-Maximum Suppression: keep the best box, drop boxes overlapping it, repeat."""
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


class ObjectDetector:
    def __init__(self, model_path: Path, score_thr: float = 0.35, nms_thr: float = 0.45,
                 threads: int = 0):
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
        self.size = (h if isinstance(h, int) else 640, w if isinstance(w, int) else 640)
        self.score_thr, self.nms_thr = score_thr, nms_thr
        self._grid, self._stride = self._make_grid()

    def _make_grid(self):
        grids, strides = [], []
        for s in (8, 16, 32):
            gh, gw = self.size[0] // s, self.size[1] // s
            xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((gh * gw, 1), s))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def preprocess(self, img: np.ndarray):
        """Letterbox: resize keeping the aspect ratio, pad the rest with grey (114)."""
        h, w = img.shape[:2]
        r = min(self.size[0] / h, self.size[1] / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        padded = np.full((self.size[0], self.size[1], 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)
        return blob, r

    def detect(self, img: np.ndarray) -> list:
        blob, r = self.preprocess(img)
        out = self.session.run(None, {self.input_name: blob})[0][0]  # (8400, 85)
        centre = (out[:, :2] + self._grid) * self._stride
        size = np.exp(np.clip(out[:, 2:4], -10, 10)) * self._stride
        cls_prob = out[:, 5:]
        cls = cls_prob.argmax(axis=1)
        scores = out[:, 4] * cls_prob[np.arange(len(cls)), cls]
        keep = scores > self.score_thr
        if not keep.any():
            return []
        boxes = np.concatenate([centre - size / 2, centre + size / 2], axis=1)[keep] / r
        scores, cls = scores[keep], cls[keep]
        h, w = img.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        # class-aware NMS: shift each class far apart so boxes of different classes never overlap
        shifted = boxes + cls[:, None].astype(np.float32) * 10000.0
        idx = nms(shifted, scores, self.nms_thr)
        return [Detection(box=boxes[i], score=float(scores[i]), cls=int(cls[i])) for i in idx]
