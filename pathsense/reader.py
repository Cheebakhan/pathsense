"""Reads signs and printed text aloud (OCR) with RapidOCR (PaddleOCR models on ONNX Runtime).

Two networks: a text DETECTOR (DBNet) finds where the text is, then a text RECOGNISER (CRNN)
reads each line. We then sort the lines into reading order: top to bottom, left to right.
"""
import numpy as np


class TextReader:
    def __init__(self, min_score: float = 0.5):
        from rapidocr_onnxruntime import RapidOCR

        self.engine = RapidOCR()
        self.min_score = min_score

    def read(self, img) -> list:
        """Returns [(text, score, box)] in reading order."""
        result, _ = self.engine(img)
        if not result:
            return []
        items = []
        for box, text, score in result:
            if float(score) >= self.min_score and text.strip():
                items.append((text.strip(), float(score), np.asarray(box, dtype=float)))
        return reading_order(items)


def reading_order(items):
    if not items:
        return []
    heights = [b[:, 1].max() - b[:, 1].min() for _, _, b in items]
    tol = 0.6 * float(np.median(heights))
    rows = []
    for it in sorted(items, key=lambda it: it[2][:, 1].mean()):
        y = it[2][:, 1].mean()
        if rows and abs(rows[-1][0] - y) <= tol:
            rows[-1][1].append(it)
        else:
            rows.append([y, [it]])
    return [it for _, row in rows for it in sorted(row, key=lambda it: it[2][:, 0].min())]


def text_phrase(items, max_words: int = 40) -> str:
    if not items:
        return "I can't find any text. Try holding it closer and steady."
    words = " ".join(t for t, _, _ in items).split()
    text = " ".join(words[:max_words])
    return f"The text says: {text}"
