"""'What colour is this?' - names the main colours of whatever is held in the centre of the view
(clothes, a folder, a bag).

1. Take the central part of the frame and convert it to the CIE Lab colour space, where
   straight-line distance matches how different two colours look to a human.
2. k-means clustering (k = 3) groups the pixels into 3 dominant colours with their shares.
3. Each cluster is named by the nearest colour in a small named palette (in Lab).
4. Edge density (Canny) says whether the surface is plain or patterned.
"""
import cv2
import numpy as np

# name -> BGR
PALETTE = {
    "black": (25, 25, 25), "dark grey": (75, 75, 75), "grey": (128, 128, 128),
    "light grey": (195, 195, 195), "white": (245, 245, 245),
    "red": (40, 40, 210), "dark red": (30, 30, 125), "maroon": (40, 25, 100), "pink": (180, 130, 240),
    "orange": (0, 140, 255), "yellow": (0, 215, 240), "beige": (170, 205, 225), "brown": (40, 75, 125),
    "olive": (40, 120, 120), "green": (60, 160, 60), "dark green": (35, 85, 30), "light green": (130, 225, 150),
    "teal": (140, 140, 30), "light blue": (230, 195, 130), "blue": (200, 110, 35), "navy blue": (90, 40, 20),
    "purple": (130, 50, 120), "lavender": (230, 170, 200),
}
_NAMES = list(PALETTE)
_LAB = cv2.cvtColor(np.array([[PALETTE[n] for n in _NAMES]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0].astype(float)


def nearest_colour_name(lab) -> str:
    return _NAMES[int(np.argmin(((_LAB - np.asarray(lab, float)) ** 2).sum(axis=1)))]


def centre_crop(img, frac: float = 0.45):
    h, w = img.shape[:2]
    ch, cw = int(h * frac), int(w * frac)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]


def analyse_colours(img, k: int = 3):
    """Returns ([(name, share)], patterned: bool) for the centre of the image."""
    crop = cv2.resize(centre_crop(img), (96, 96), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centres = cv2.kmeans(lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(labels.ravel(), minlength=k) / len(labels)
    merged = {}
    for c, s in zip(centres, shares):
        name = nearest_colour_name(c)
        merged[name] = merged.get(name, 0.0) + float(s)
    colours = sorted(merged.items(), key=lambda kv: -kv[1])
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.Canny(gray, 60, 150)
    patterned = float((edges > 0).mean()) > 0.08
    return colours, patterned


def colour_phrase(img) -> str:
    colours, patterned = analyse_colours(img)
    main = [n for n, s in colours if s >= 0.15]
    texture = "Patterned" if patterned else "Plain"
    if len(main) == 1:
        return f"{texture}. Mostly {main[0]}."
    return f"{texture}. Mostly {main[0]}, with {' and '.join(main[1:3])}."
