"""Draws the screen (for the people watching the demo; the blind user only hears the audio).

    +--------------------------------------+----------------+
    | camera view: boxes, distances,       |  PATHSENSE     |
    | 2x3 zone grid, instruction banner    |  depth map     |
    |                                      |  speed (ms)    |
    +--------------------------------------+  status        |
    | spoken log: what was said and why    |  keys          |
    +--------------------------------------+----------------+
"""
import math

import cv2
import numpy as np

W, H = 1280, 720
VIEW_W, VIEW_H = 960, 540
PANEL_X = VIEW_W

BG = (22, 22, 26)
PANEL = (34, 32, 30)
WHITE = (235, 235, 235)
GREY = (150, 150, 150)
DIM = (95, 95, 95)
GREEN = (90, 205, 95)
AMBER = (0, 175, 255)
RED = (70, 70, 235)
ACCENT = (210, 175, 60)
FONT = cv2.FONT_HERSHEY_DUPLEX


def put(img, text, org, scale=0.5, color=WHITE, thick=1, shadow=True):
    x, y = int(org[0]), int(org[1])
    if shadow:  # same thickness, offset by 1 px (a thicker shadow is wider and leaves ghost letters)
        cv2.putText(img, text, (x + 1, y + 1), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def text_width(text, scale=0.5, thick=1):
    return cv2.getTextSize(text, FONT, scale, thick)[0][0]


def blend_rect(img, p1, p2, color, alpha):
    x1, y1 = max(int(p1[0]), 0), max(int(p1[1]), 0)
    x2, y2 = min(int(p2[0]), img.shape[1]), min(int(p2[1]), img.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def danger_colour(danger: float):
    return GREEN if danger < 0.5 else AMBER if danger < 1.2 else RED


def wrap(text, width_px, scale=0.45):
    words, lines, line = text.split(), [], ""
    for w in words:
        test = (line + " " + w).strip()
        if text_width(test, scale) > width_px and line:
            lines.append(line)
            line = w
        else:
            line = test
    if line:
        lines.append(line)
    return lines


def draw_view(frame, res, zone_cfg):
    view = cv2.resize(frame, (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA)
    sx, sy = VIEW_W / frame.shape[1], VIEW_H / frame.shape[0]
    zones = res.zones
    # zone grid
    bands = (zone_cfg.upper_band, zone_cfg.lower_band)
    for r, band in enumerate(bands):
        y1, y2 = band[0] * VIEW_H, band[1] * VIEW_H
        for c in range(3):
            x1, x2 = c * VIEW_W / 3, (c + 1) * VIEW_W / 3
            blocked = bool(zones.blocked[r, c])
            if blocked:
                blend_rect(view, (x1, y1), (x2, y2), RED, 0.22)
            col = RED if blocked else (70, 140, 70)
            cv2.rectangle(view, (int(x1) + 2, int(y1)), (int(x2) - 2, int(y2)), col, 2 if blocked else 1)
            d = zones.distance[r, c]
            label = f"{('HEAD', 'BODY')[r]}-{'LMR'[c]}  " + (f"{d:.1f} m" if not math.isnan(d) else f"{zones.nearness[r, c]:.2f}")
            put(view, label, (x1 + 8, y1 + 18), 0.45, RED if blocked else (170, 220, 170))
    # detections
    for d in res.dets:
        x1, y1, x2, y2 = (d.box * [sx, sy, sx, sy]).astype(int)
        col = danger_colour(d.danger) if d.danger else GREY
        cv2.rectangle(view, (x1, y1), (x2, y2), col, 2)
        dist = f" {d.distance_m:.1f}m" if d.distance_m is not None else ""
        label = f"{d.name}{dist}"
        tw = text_width(label, 0.5)
        cv2.rectangle(view, (x1, max(y1 - 22, 0)), (x1 + tw + 10, max(y1, 22)), col, -1)
        put(view, label, (x1 + 5, max(y1 - 6, 16)), 0.5, (20, 20, 20), shadow=False)
        if d.distance_source:
            put(view, f"by {d.distance_source}", (x1 + 4, y2 - 6), 0.38, col)
    # instruction banner
    heading = zones.heading
    col = GREEN if heading == "ahead" else RED if heading == "stop" else AMBER
    arrow = {"left": "<<  ", "right": "", "ahead": "", "stop": ""}[heading]
    tail = "  >>" if heading == "right" else ""
    text = f"{arrow}{zones.instruction.upper()}{tail}"
    tw = text_width(text, 0.8, 2)
    x0 = (VIEW_W - tw) // 2
    cv2.rectangle(view, (x0 - 18, 8), (x0 + tw + 18, 48), col, -1)
    put(view, text, (x0, 38), 0.8, (15, 15, 15), 2, shadow=False)
    return view


def draw_log(canvas, log):
    cv2.rectangle(canvas, (0, VIEW_H), (VIEW_W, H), BG, -1)
    put(canvas, "SPOKEN CUES  (newest first)", (16, VIEW_H + 24), 0.5, ACCENT)
    y = VIEW_H + 52
    for i, (clock, text, urgent, reason) in enumerate(list(log)[:5]):
        col = RED if urgent else (WHITE if i == 0 else GREY)
        tag = "URGENT " if urgent else ""
        put(canvas, f"{clock}  {tag}{text}", (16, y), 0.52 if i == 0 else 0.47, col)
        if reason:
            put(canvas, f"why: {reason}", (16 + 610, y), 0.4, DIM)
        y += 26


def draw_depth(canvas, nearness, zone_cfg, x, y, w=300, h=169):
    img = cv2.applyColorMap((nearness * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    img = cv2.resize(img, (w, h))
    for band in (zone_cfg.upper_band, zone_cfg.lower_band):
        for fy in band:
            cv2.line(img, (0, int(fy * h)), (w, int(fy * h)), (220, 220, 220), 1)
    for fx in (1 / 3, 2 / 3):
        cv2.line(img, (int(fx * w), int(zone_cfg.upper_band[0] * h)), (int(fx * w), int(zone_cfg.lower_band[1] * h)), (220, 220, 220), 1)
    canvas[y:y + h, x:x + w] = img


def draw_panel(canvas, res, status):
    x0 = PANEL_X
    cv2.rectangle(canvas, (x0, 0), (W, H), PANEL, -1)
    put(canvas, "PATHSENSE", (x0 + 12, 34), 0.9, ACCENT, 2)
    put(canvas, "AI navigation assistant", (x0 + 12, 56), 0.45, GREY)
    put(canvas, "DEPTH MAP  (bright = near)", (x0 + 12, 86), 0.42, GREY)
    draw_depth(canvas, res.nearness, status["zone_cfg"], x0 + 10, 94)
    y = 290
    put(canvas, "SPEED  (laptop CPU, ms)", (x0 + 12, y), 0.42, GREY)
    y += 8
    t = res.timings
    for label, key, full in (("Detect", "det_ms", 200), ("Depth", "depth_ms", 200),
                             ("Reason", "plan_ms", 20), ("Camera->cue", "total_ms", 300)):
        y += 24
        v = t.get(key, 0.0)
        put(canvas, label, (x0 + 12, y), 0.45)
        bx = x0 + 130
        cv2.rectangle(canvas, (bx, y - 11), (bx + 120, y - 1), (60, 60, 60), -1)
        frac = min(v / full, 1.0)
        col = GREEN if v < full * 0.6 else AMBER if v < full else RED
        cv2.rectangle(canvas, (bx, y - 11), (bx + int(120 * frac), y - 1), col, -1)
        put(canvas, f"{v:.0f}", (bx + 126, y), 0.45)
    y += 26
    put(canvas, f"{status['fps']:.1f} frames/s", (x0 + 12, y), 0.5, WHITE)
    y += 34
    put(canvas, "STATUS", (x0 + 12, y), 0.42, GREY)
    rows = [
        ("Voice", "ON" if status["voice"] else "OFF", GREEN if status["voice"] else RED),
        ("Sonar beeps", "ON" if status["sonar"] else "OFF", GREEN if status["sonar"] else GREY),
        ("Directions", status["direction_style"], WHITE),
        ("Depth scale", {"prior": "rough default", "scale": "from objects", "scale+shift": "fitted (best)"}[status["depth_mode"]],
         AMBER if status["depth_mode"] == "prior" else GREEN),
        ("Field of view", f"{status['fov']:.0f} deg", WHITE),
        ("Privacy", "100% on device", GREEN),
    ]
    for label, val, col in rows:
        y += 22
        put(canvas, label, (x0 + 12, y), 0.45)
        put(canvas, val, (x0 + 150, y), 0.45, col)
    if status.get("message"):
        y += 30
        for line in wrap(status["message"], 290, 0.45)[:2]:
            put(canvas, line, (x0 + 12, y), 0.45, AMBER)
            y += 20
    keys = ["SPACE describe   R read text", "C colour   V voice   S sonar", "O clock/words   K calibrate", "Q quit"]
    y = H - 16 - 20 * (len(keys) - 1)
    for k in keys:
        put(canvas, k, (x0 + 12, y), 0.42, DIM)
        y += 20


def render(frame, res, status, log):
    canvas = np.full((H, W, 3), BG, dtype=np.uint8)
    canvas[:VIEW_H, :VIEW_W] = draw_view(frame, res, status["zone_cfg"])
    draw_log(canvas, log)
    draw_panel(canvas, res, status)
    return canvas
