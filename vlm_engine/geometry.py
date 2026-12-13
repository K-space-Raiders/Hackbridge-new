"""Digitize visible markers using image-only plot and legend calibration."""

import math
import re

import cv2
import numpy as np
from PIL import Image


LEGEND_PROMPT = (
    "Transcribe the single legend label shown in this crop. If it wraps, "
    "join its lines with one space. Preserve spelling, case, and punctuation. "
    "Return only the label in one line."
)


def crop_box(box, size):
    if (not isinstance(box, list) or len(box) != 4
            or any(type(value) is not int for value in box)):
        raise ValueError("crop must be [left, top, right, bottom] in integer pixels")
    left, top, right, bottom = box
    if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
        raise ValueError("crop is outside the image or empty")
    return box


def axis_map(ticks):
    if not isinstance(ticks, list) or len(ticks) < 2:
        raise ValueError("axis needs at least two [pixel, value] ticks")
    if any(not isinstance(pair, list) or len(pair) != 2 for pair in ticks):
        raise ValueError("axis ticks must be [pixel, value] pairs")
    if any(type(v) not in (int, float) or not math.isfinite(v) for pair in ticks for v in pair):
        raise ValueError("axis ticks must contain finite numbers")
    pixels, values = np.array(ticks, dtype=float).T
    if np.ptp(pixels) == 0 or np.ptp(values) == 0 or len(set(pixels)) != len(pixels):
        raise ValueError("axis ticks need distinct pixel positions and a nonzero value span")
    slope, offset = np.polyfit(pixels, values, 1)
    if max(abs(slope * pixels + offset - values)) > np.ptp(values) * .01:
        raise ValueError("tick anchors are inconsistent with a linear axis")
    return slope, offset


def marker_pixels(pixels, marker, blocked):
    radius = marker["radius"]
    color = marker["rgb"]
    style = marker.get("style", "filled")
    if type(radius) not in (int, float) or not math.isfinite(radius) or not 2 <= radius <= 30:
        raise ValueError("marker radius must be in [2, 30] pixels")
    if not isinstance(color, list) or len(color) != 3 or any(
        type(channel) is not int or not 0 <= channel <= 255 for channel in color
    ):
        raise ValueError("marker rgb must have three integer channels in [0, 255]")
    if style not in {"filled", "hollow"}:
        raise ValueError("marker style must be filled or hollow")

    color = np.array(color, dtype=np.float32)
    tolerance = marker.get("color_tolerance", 88)
    if type(tolerance) not in (int, float) or not 0 < tolerance <= 150:
        raise ValueError("color_tolerance must be in (0, 150]")
    distance = np.linalg.norm(pixels - color, axis=2)
    mask = (distance <= tolerance).astype(np.float32)
    extent = math.ceil(radius * 1.55)
    yy, xx = np.ogrid[-extent:extent + 1, -extent:extent + 1]
    rr = np.hypot(xx, yy) / radius
    if style == "hollow":
        positive = (rr >= .63) & (rr <= 1.05)
        negative = rr < .48
        threshold = .49
    else:
        positive = rr <= .68
        negative = (rr >= 1.08) & (rr <= 1.48)
        threshold = .64
    kernel = positive / positive.sum() - .70 * negative / negative.sum()
    response = cv2.filter2D(mask, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
    if style == "filled":
        # A narrow stroke can cross a disk, but it cannot occupy most directions.
        height, width = mask.shape
        pad = math.ceil(radius)
        padded = np.pad(mask.astype(np.uint8), pad)
        support = np.zeros(mask.shape, dtype=np.uint8)
        for angle in np.arange(8) * (np.pi / 4):
            dx = round(np.cos(angle) * radius * .7)
            dy = round(np.sin(angle) * radius * .7)
            support += padded[pad + dy:pad + dy + height, pad + dx:pad + dx + width]
        response[support < 6] = -1
    else:
        # A hollow marker surrounds the centre. Error-bar strokes and caps
        # generally support only a subset of the ring's directions.
        angles = np.mod(np.arctan2(yy, xx) + np.pi / 8, 2 * np.pi)
        sectors = np.floor(angles / (np.pi / 4)).astype(np.uint8)
        supported = []
        for sector in range(8):
            wedge = positive & (sectors == sector)
            local_ink = cv2.filter2D(
                mask, cv2.CV_32F, wedge / wedge.sum(), borderType=cv2.BORDER_CONSTANT
            )
            supported.append(local_ink >= .16)
        support = np.sum(supported, axis=0)
        opposite = np.sum(np.logical_and(supported[:4], supported[4:]), axis=0)
        response[(support < 5) | (opposite < 2)] = -1
        response += .025 * support
    response[blocked] = -1
    width = 2 * math.ceil(radius * 1.4) + 1
    peaks = response == cv2.dilate(response, np.ones((width, width), np.uint8))
    yy, xx = np.where(peaks & (response >= threshold))
    # Break ties on flat peaks before enforcing one centre per local response.
    selected = []
    for idx in np.argsort(-response[yy, xx], kind="stable"):
        x, y = int(xx[idx]), int(yy[idx])
        if style == "hollow":
            # The top response in a narrow x band wins for a single-valued curve.
            unique = all(abs(x - px) > radius * 1.4 for px, _ in selected)
        else:
            unique = all(max(abs(x - px), abs(y - py)) > radius * 1.4 for px, py in selected)
        if unique:
            selected.append((x, y))
    return sorted(selected)


def digitize(image_path, hints, transcribe):
    """Return chart data and the verbatim legend replies used to name its curves."""
    try:
        return calibrated_chart(image_path, hints, transcribe)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid plot calibration: {exc}") from exc


def calibrated_chart(image_path, hints, transcribe):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    plot = crop_box(hints["plot"], image.size)
    left, top, right, bottom = plot
    pixels = np.array(image.crop(plot), dtype=np.float32)
    blocked = np.zeros((bottom - top, right - left), dtype=bool)
    def block_boxes(mask, boxes):
        for box in boxes:
            x1, y1, x2, y2 = crop_box(box, image.size)
            a, b, c, d = max(x1, left), max(y1, top), min(x2, right), min(y2, bottom)
            if a < c and b < d:
                mask[b-top:d-top, a-left:c-left] = True

    block_boxes(blocked, hints.get("exclude", []))

    chart = {"chart_type": "line", "series": []}
    scales = []
    for key in ("x_axis", "y_axis"):
        axis = hints[key]
        scales.append(axis_map(axis["ticks"]))
        chart[key] = {"name": axis.get("name"), "unit": axis.get("unit"), "scale": "linear"}
    (sx, ox), (sy, oy) = scales

    legend = []
    for marker in hints["series"]:
        raw = ""
        if "legend" in marker:
            snippet = image.crop(crop_box(marker["legend"], image.size))
            scale = max(1, min(6, 160 / snippet.height))
            snippet = snippet.resize(
                (round(snippet.width * scale), round(snippet.height * scale)),
                Image.Resampling.LANCZOS,
            )
            raw = transcribe(snippet, LEGEND_PROMPT)
        name = re.sub(r"\s+", " ", raw.strip().strip('"')).strip() or None
        legend.append(raw)
        blocked_series = blocked.copy()
        block_boxes(blocked_series, marker.get("exclude", []))
        points = [
            {"x": round(float(sx * (x + left) + ox), 6),
             "y": round(float(sy * (y + top) + oy), 6)}
            for x, y in marker_pixels(pixels, marker, blocked_series)
        ]
        chart["series"].append({"name": name, "points": sorted(points, key=lambda p: p["x"])})
    return chart, legend
