"""Deterministic image degradations used to extend the test split. Geometry is never changed, so labels stay valid."""
from __future__ import annotations

import cv2
import numpy as np

# group -> (Vietnamese title, degradation types)
GROUPS = {
    "lighting": ("Ánh sáng kém", ("dark", "overexposed", "uneven")),
    "resolution": ("Độ phân giải thấp", ("lowres", "pixelated", "lowres_jpeg")),
    "coloring": ("Bị tô màu", ("highlighter", "paint", "spray")),
    "drawing": ("Bị vẽ lên", ("scribble", "symbols", "hatching")),
    "occlusion": ("Bị che lấp", ("object", "tape", "fingers")),
}
LEVELS = (1, 2, 3)
# Share of a ground-truth box that may be hidden before its label stops being trustworthy.
MAX_GT_COVER = 0.40
AREA = {1: .10, 2: .20, 3: .32}
SHORT_SIDE = {1: 240, 2: 160, 3: 100}
INKS = ((25, 25, 25), (30, 30, 200), (190, 60, 20), (40, 140, 30))
PAINTS = ((40, 40, 210), (200, 90, 30), (50, 160, 40), (30, 200, 235), (170, 50, 150))


def _lighting(image, kind, level, rng, box):
    h, w = image.shape[:2]
    x = image.astype(np.float32) / 255
    if kind == "dark":
        gamma, noise = {1: (1.8, 2), 2: (2.6, 5), 3: (3.6, 8)}[level]
        out = x ** gamma + rng.normal(0, noise / 255, x.shape)
        params = {"gamma": gamma, "noise_sigma": noise}
    elif kind == "overexposed":
        gain = {1: 1.4, 2: 1.8, 3: 2.4}[level]
        out = x * gain + .04 * level
        params = {"gain": gain}
    else:
        floor = {1: .50, 2: .30, 3: .15}[level]
        angle = float(rng.uniform(0, 2 * np.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ramp = np.cos(angle) * (xx - (box[0] + box[2]) / 2) / w + np.sin(angle) * (yy - (box[1] + box[3]) / 2) / h
        shade = floor + (1.15 - floor) / (1 + np.exp(-ramp * 14))
        out = x * shade[..., None]
        params = {"shadow_factor": floor, "angle_deg": round(np.degrees(angle), 1)}
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8), params


def _resolution(image, kind, level):
    h, w = image.shape[:2]
    scale = min(1., SHORT_SIDE[level] / min(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    params = {"effective_width": size[0], "effective_height": size[1]}
    if kind == "lowres_jpeg":
        quality = {1: 45, 2: 25, 3: 12}[level]
        small = cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
        params["jpeg_quality"] = quality
    mode = cv2.INTER_NEAREST if kind == "pixelated" else cv2.INTER_LINEAR
    return cv2.resize(small, (w, h), interpolation=mode), params


def _blob(shape, box, area, rng):
    """Hand-painted looking region: several overlapping strokes inside the bottle box."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    mask = np.zeros(shape, np.uint8)
    height = min(bh * .8, area * bw * bh / (bw * .8))
    top = rng.uniform(y1 + .05 * bh, max(y1 + .05 * bh + 1, y2 - .05 * bh - height))
    strokes = max(2, int(np.ceil(height / (bw * .22))))
    thick = max(2, round(height / strokes * 1.25))
    for i in range(strokes):
        y = top + (i + .5) * height / strokes
        a = (round(x1 + bw * rng.uniform(.06, .18)), round(y + rng.uniform(-.2, .2) * thick))
        b = (round(x2 - bw * rng.uniform(.06, .18)), round(y + rng.uniform(-.2, .2) * thick))
        cv2.line(mask, a, b, 255, thick, cv2.LINE_AA)
    return mask


def _coloring(image, kind, level, rng, box, shrink):
    color = np.array(PAINTS[rng.integers(len(PAINTS))], np.float32)
    mask = _blob(image.shape[:2], box, AREA[level] * shrink, rng).astype(np.float32) / 255
    alpha = {"highlighter": .45, "paint": .97, "spray": .85}[kind]
    if kind == "spray":
        width = box[2] - box[0]
        mask = cv2.GaussianBlur(mask, (0, 0), max(1., width * .05))
        mask *= rng.uniform(.55, 1., mask.shape).astype(np.float32)
    weight = (mask * alpha)[..., None]
    out = image * (1 - weight) + color * weight
    return out.round().astype(np.uint8), weight[..., 0] > .6, {"alpha": alpha, "color_bgr": color.astype(int).tolist()}


def _drawing(image, kind, level, rng, box, shrink):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    out, mask = image.copy(), np.zeros(image.shape[:2], np.uint8)
    color = INKS[rng.integers(len(INKS))]
    thick = max(2, round(bw * shrink * {1: .02, 2: .03, 3: .04}[level]))

    def point(margin=.08):
        return np.array([rng.uniform(x1 + margin * bw, x2 - margin * bw), rng.uniform(y1 + margin * bh, y2 - margin * bh)])

    def line(points):
        pts = np.round(points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, color, thick, cv2.LINE_AA)
        cv2.polylines(mask, [pts], False, 255, thick)

    count = {1: 2, 2: 4, 3: 7}[level]
    if kind == "scribble":
        for _ in range(count):
            start, t = point(), np.linspace(0, rng.uniform(2, 4) * 2 * np.pi, 120)
            drift = np.linspace(-.3, .3, 120) * bw * rng.choice([-1, 1])
            line(np.stack([np.clip(start[0] + drift + np.cos(t) * bw * .14, x1, x2),
                           np.clip(start[1] + np.sin(t) * bw * .2 + t / t[-1] * bw * .2, y1, y2)], 1))
    elif kind == "symbols":
        for i in range(count):
            (cx, cy), r = point(.2), bw * rng.uniform(.13, .24)
            shape = (i + int(rng.integers(4))) % 4
            if shape == 0:
                line([(cx - r, cy - r), (cx + r, cy + r)]); line([(cx + r, cy - r), (cx - r, cy + r)])
            elif shape == 1:
                t = np.linspace(0, 2 * np.pi, 60)
                line(np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1))
            elif shape == 2:
                line([(cx - r, cy), (cx - r * .2, cy + r * .8), (cx + r, cy - r)])
            else:
                line([(cx, cy - r), (cx + r, cy + r), (cx - r, cy + r), (cx, cy - r)])
    else:
        cx, cy = point(.25)
        size, steps = bw * {1: .22, 2: .32, 3: .42}[level], 3 + 2 * level
        for k in np.linspace(-1, 1, steps):
            line([(cx - size, cy + k * size), (cx + size, cy + k * size - size * .5)])
            if level > 1:
                line([(cx + k * size, cy - size), (cx + k * size - size * .4, cy + size)])
    return out, mask > 0, {"color_bgr": list(color), "thickness_px": thick}


def _occlusion(image, kind, level, rng, box, shrink):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    mask, area = np.zeros((h, w), np.uint8), AREA[level] * shrink
    side = int(rng.integers(2))
    if kind == "tape":
        height, slope = area * bh, rng.uniform(-.15, .15) * bw
        y = rng.uniform(y1 + height / 2, y2 - height / 2)
        pts = [(x1 - .08 * bw, y - height / 2 - slope), (x2 + .08 * bw, y - height / 2 + slope),
               (x2 + .08 * bw, y + height / 2 + slope), (x1 - .08 * bw, y + height / 2 - slope)]
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255, cv2.LINE_AA)
        color = np.array([(60, 60, 60), (150, 195, 215), (200, 200, 200)][rng.integers(3)], np.float32)
    elif kind == "object":
        depth = rng.uniform(.45, .75)
        height = min(.75 * bh, area * bh / depth)
        y = rng.uniform(y1, y2 - height)
        out_x = rng.uniform(.25, .5) * bw
        left, right = (x1 - out_x, x1 + depth * bw) if side == 0 else (x2 - depth * bw, x2 + out_x)
        corners = cv2.boxPoints((((left + right) / 2, y + height / 2), (right - left, height), rng.uniform(-8, 8)))
        cv2.fillPoly(mask, [np.round(corners).astype(np.int32)], 255, cv2.LINE_AA)
        color = np.array([(95, 135, 170), (70, 75, 80), (120, 90, 60), (60, 95, 60)][rng.integers(4)], np.float32)
    else:
        fingers, depth = level + 1, rng.uniform(.6, .85)
        thick = min(area * bh / (fingers * depth), .2 * bh)
        pitch = thick * 1.08
        y = rng.uniform(y1 + thick / 2, max(y1 + thick / 2 + 1, y2 - pitch * fingers))
        for i in range(fingers):
            tip = depth * bw * rng.uniform(.85, 1.) - thick / 2
            a = (x1 - .9 * bw, x1 + tip) if side == 0 else (x2 + .9 * bw, x2 - tip)
            yi, tilt = y + i * pitch, rng.uniform(-.05, .05) * bw
            cv2.line(mask, (round(a[0]), round(yi + tilt)), (round(a[1]), round(yi)), 255, max(2, round(thick)), cv2.LINE_AA)
        color = np.array([(135, 170, 215), (95, 130, 180), (70, 95, 140)][rng.integers(3)], np.float32)
    # Soft shading, grain and a contact shadow keep the occluder from looking like a flat cut-out.
    inside = cv2.distanceTransform((mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    shade = .68 + .32 * np.clip(inside / max(2., bw * .10), 0, 1)
    texture = color * shade[..., None] + rng.normal(0, 4, (h, w, 1))
    alpha = (mask.astype(np.float32) / 255)[..., None]
    shadow = cv2.GaussianBlur(mask, (0, 0), max(1., bw * .04)).astype(np.float32)[..., None] / 255
    out = image * (1 - .35 * shadow) * (1 - alpha) + texture * alpha
    return np.clip(out, 0, 255).astype(np.uint8), mask > 127, {"color_bgr": color.astype(int).tolist()}


def cover_fractions(mask, boxes):
    """Hidden share of every pixel-space (x1, y1, x2, y2) box."""
    h, w = mask.shape
    result = []
    for x1, y1, x2, y2 in boxes:
        a, b = max(0, int(np.floor(x1))), min(w, int(np.ceil(x2)))
        c, d = max(0, int(np.floor(y1))), min(h, int(np.ceil(y2)))
        result.append(float(mask[c:d, a:b].mean()) if b > a and d > c else 0.)
    return result


def degrade(image, group, kind, level, seed, bottle_box, defect_boxes=(), attempts=200):
    """Return (image, details). Opaque marks are re-drawn until every defect box stays at least 60% visible."""
    if group not in GROUPS or kind not in GROUPS[group][1] or level not in LEVELS:
        raise ValueError(f"Unknown degradation: {group}/{kind}/level {level}")
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR image")
    rng = np.random.default_rng(seed)
    if group in ("lighting", "resolution"):
        out, params = (_lighting(image, kind, level, rng, bottle_box) if group == "lighting"
                       else _resolution(image, kind, level))
        return out, {"params": params, "bottle_cover": 0., "max_defect_cover": 0.}
    draw = {"coloring": _coloring, "drawing": _drawing, "occlusion": _occlusion}[group]
    for attempt in range(attempts):
        shrink = .85 ** (attempt // 25)          # crowded bottle: use a smaller mark rather than hide a defect
        out, mask, params = draw(image, kind, level, rng, bottle_box, shrink)
        params["shrink"] = round(shrink, 3)
        worst = max(cover_fractions(mask, defect_boxes), default=0.)
        if worst <= MAX_GT_COVER:
            return out, {"params": params, "bottle_cover": cover_fractions(mask, [bottle_box])[0], "max_defect_cover": worst}
    raise RuntimeError(f"Cannot place {group}/{kind}/level {level} without hiding a defect box")
