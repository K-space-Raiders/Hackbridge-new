"""
Axis detection, OCR tick matching, and pixel-to-value linear calibration.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from ocr_engine import OCRBox


_NUM_RE = re.compile(r"^[\+\-−]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][\+\-]?\d+)?%?$")


def _looks_like_tick_fragment(text: str) -> bool:
    """True when OCR text is a tick number that still failed parsing, not an axis title."""
    s = text.strip()
    if not s:
        return True
    stripped = s.replace("−", "-").replace("—", "-").replace("–", "-").replace(" ", "").strip("-")
    return parse_numeric(stripped) is not None or bool(re.fullmatch(r"[\d\.,%+\-]+", stripped))


def parse_numeric(text: str) -> Optional[float]:
    """Parse numeric tick text, handling unicode minus, commas, '%', and tick-mark dashes."""
    s = text.strip().replace("−", "-").replace("—", "-").replace("–", "-").replace(" ", "")
    # Vision/OCR often appends the tick mark itself, e.g. "90 -" or "0.9-".
    # Strip trailing dashes only; a leading minus is a negative sign.
    s = s.rstrip("-•·+:=,")
    if not _NUM_RE.match(s):
        return None
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1]
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


@dataclass
class PlotArea:
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AxisTick:
    value: float
    px: float
    py: float
    raw_text: str


@dataclass
class AxisCalibration:
    axis: str  # "x" or "y"
    label: str
    scale: str
    ticks: List[AxisTick]
    slope: float
    intercept: float
    r2: float

    def px_to_val(self, px_coord: float) -> float:
        return self.slope * px_coord + self.intercept

    def val_to_px(self, val: float) -> float:
        if abs(self.slope) < 1e-12:
            return 0.0
        return (val - self.intercept) / self.slope

    def to_dict(self) -> dict:
        return {
            "axis": self.axis,
            "label": self.label,
            "scale": self.scale,
            "ticks": [asdict(t) for t in self.ticks],
            "mapping": {
                "slope": round(self.slope, 8),
                "intercept": round(self.intercept, 8),
                "r2": round(self.r2, 6),
            },
        }


def detect_plot_area(img_rgb: np.ndarray) -> PlotArea:
    """
    Detect the rectangular plot axes bounding box using dark-pixel projection profiles.
    Works for standard 4-spine boxes as well as 2-spine (bottom + left) plots.
    """
    h, w, _ = img_rgb.shape
    gray = img_rgb.mean(axis=2)
    # Axis lines are dark, neutral gray/black
    is_dark = (gray < 140) & ((img_rgb.max(axis=2) - img_rgb.min(axis=2)) < 40)

    # Vertical lines (left/right spines)
    col_density = is_dark.mean(axis=0)
    # Horizontal lines (top/bottom spines)
    row_density = is_dark.mean(axis=1)

    # Left spine: strongest dark vertical line in left half [0.05w, 0.45w]
    left_region = col_density[int(0.03 * w) : int(0.45 * w)]
    x_min = int(0.03 * w) + int(np.argmax(left_region))

    # Right spine: strongest dark vertical line in right half [0.65w, 0.99w]
    right_region = col_density[int(0.65 * w) : int(0.99 * w)]
    if right_region.max() > 0.25:
        x_max = int(0.65 * w) + int(np.argmax(right_region))
    else:
        # Fallback for open-right spine (e.g. seaborn despine)
        x_max = int(0.95 * w)

    # Bottom spine: strongest dark horizontal line in bottom half [0.55h, 0.96h]
    bottom_region = row_density[int(0.55 * h) : int(0.96 * h)]
    y_max = int(0.55 * h) + int(np.argmax(bottom_region))

    # Top spine: strongest dark horizontal line in top half [0.03h, 0.35h]
    top_region = row_density[int(0.03 * h) : int(0.35 * h)]
    if top_region.max() > 0.25:
        y_min = int(0.03 * h) + int(np.argmax(top_region))
    else:
        y_min = int(0.08 * h)

    # Open frames still have measurable endpoints on the two visible spines.
    ink = gray < 170
    for line, vertical in [(ink[:, x_min], True), (ink[y_max], False)]:
        runs = ndimage.find_objects(ndimage.label(line)[0])
        if not runs:
            continue
        (span,) = max(runs, key=lambda run: run[0].stop - run[0].start)
        if span.stop - span.start > 0.35 * len(line):
            if vertical:
                y_min = span.start
            else:
                x_max = span.stop - 1

    return PlotArea(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _robust_linear_fit(coords: np.ndarray, values: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
    """
    RANSAC-style robust linear regression to reject stray OCR numbers
    (e.g., from titles or annotations).
    """
    n = len(coords)
    if n < 2:
        raise ValueError(f"Need at least 2 ticks to calibrate axis, got {n}")
    best_inliers = None
    best_score = (0, 0.0)
    # A merged label like "910" must not inflate the tolerance for every pair.
    tol_px = max(3.0, 0.012 * np.ptp(coords))

    for i in range(n):
        for j in range(i + 1, n):
            if values[i] == values[j] or abs(coords[j] - coords[i]) < 5:
                continue
            s = (values[j] - values[i]) / (coords[j] - coords[i])
            b = values[i] - s * coords[i]
            resid = np.abs(values - (s * coords + b))
            inliers = resid <= abs(s) * tol_px
            score = (int(inliers.sum()), float(np.ptp(coords[inliers])))
            if score > best_score:
                best_score = score
                best_inliers = inliers

    if best_inliers is None or (n >= 3 and best_score[0] < 3):
        raise ValueError("No consistent linear tick mapping")

    c_in = coords[best_inliers]
    v_in = values[best_inliers]
    slope, intercept = np.polyfit(c_in, v_in, 1)
    pred = slope * c_in + intercept
    ss_res = np.sum((v_in - pred) ** 2)
    ss_tot = np.sum((v_in - v_in.mean()) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-12) if ss_tot > 1e-12 else 1.0
    return float(slope), float(intercept), float(r2), best_inliers


def _refine_tick_position(
    img_rgb: np.ndarray,
    plot: PlotArea,
    axis: str,
    approx_coord: float,
    search_radius: int = 8,
) -> float:
    """
    Snap tick coordinate to the actual tick mark pixel on the spine if visible.
    """
    # Use the nearest local peak. A uniform spine has no tick evidence.
    oriented = img_rgb if axis == "x" else img_rgb.transpose(1, 0, 2)
    spine = plot.y_max if axis == "x" else plot.x_min
    start = max(0, round(approx_coord) - search_radius)
    strip = oriented[max(0, spine - 7) : spine + 8, start : round(approx_coord) + search_radius + 1]
    density = (strip.mean(axis=2) < 160).sum(axis=0)
    peaks = np.flatnonzero(density >= np.median(density) + 3)
    if len(peaks):
        return float(start + peaks[np.argmin(abs(start + peaks - approx_coord))])
    return float(approx_coord)


def calibrate_axes(
    img_rgb: np.ndarray,
    plot: PlotArea,
    ocr_boxes: List[OCRBox],
) -> Tuple[AxisCalibration, AxisCalibration, Dict[str, List[OCRBox]]]:
    """
    Classify OCR boxes into X ticks, Y ticks, axis labels, title, and legend candidates,
    then calibrate linear pixel->value mappings for X and Y axes.
    """
    x_tick_candidates: List[AxisTick] = []
    y_tick_candidates: List[AxisTick] = []
    x_label_boxes: List[OCRBox] = []
    y_label_boxes: List[OCRBox] = []
    title_boxes: List[OCRBox] = []
    legend_boxes: List[OCRBox] = []

    margin = max(45, 0.08 * min(img_rgb.shape[:2]))
    for box in ocr_boxes:
        val = parse_numeric(box.text)
        # Below bottom spine -> X tick or X label
        if (
            box.cy > plot.y_max + 5
            and box.y_min >= plot.y_max - 10
            and box.x_max >= plot.x_min - 20
            and box.x_min <= plot.x_max + 20
        ):
            if val is not None and box.y_min <= plot.y_max + margin:
                # Vision sometimes returns several labels as a single word.
                # Split only at wide blank gaps in the underlying ink.
                left = max(0, int(box.x_min))
                patch = img_rgb[max(plot.y_max + 8, int(box.y_min)) : round(box.y_max), left : round(box.x_max)]
                cols = np.flatnonzero((patch.mean(axis=2) < 160).any(axis=0))
                parts = np.split(cols, np.where(np.diff(cols) > max(5, box.height * 0.32))[0] + 1)
                digits = box.text.replace(" ", "")
                if len(parts) > 1 and digits.isdigit():
                    widths = np.array([np.ptp(part) + 1 for part in parts])
                    cuts = np.rint(widths.cumsum() * len(digits) / widths.sum()).astype(int)
                    for part, a, b in zip(parts, [0, *cuts], cuts):
                        if b > a:
                            center = left + (part[0] + part[-1]) / 2
                            x_tick_candidates.append(
                                AxisTick(float(digits[a:b]), center, float(plot.y_max), digits[a:b])
                            )
                else:
                    px = _refine_tick_position(img_rgb, plot, "x", box.cx)
                    x_tick_candidates.append(AxisTick(val, px, float(plot.y_max), box.text))
            elif not _looks_like_tick_fragment(box.text) and re.search(r"[^\W\d_]{2}", box.text):
                x_label_boxes.append(box)
        # Left of left spine -> Y tick or Y label
        elif (
            box.x_max <= plot.x_min + max(8, min(20, box.height * 0.5))
            and box.y_max >= plot.y_min - 20
            and box.y_min <= plot.y_max + 20
        ):
            if val is not None and box.x_max >= plot.x_min - max(80, margin):
                py = _refine_tick_position(img_rgb, plot, "y", box.cy)
                y_tick_candidates.append(AxisTick(value=val, px=float(plot.x_min), py=py, raw_text=box.text))
            elif box.cy >= plot.y_min and not _looks_like_tick_fragment(box.text):
                y_label_boxes.append(box)
        # Above top spine -> Title
        elif box.y_max <= plot.y_min + 5 and any(c.isalnum() for c in box.text):
            title_boxes.append(box)
        # Inside plot area -> Legend candidates (non-numeric or text)
        elif (
            box.x_min >= plot.x_min
            and box.x_max <= plot.x_max
            and box.y_min >= plot.y_min
            and box.y_max <= plot.y_max
        ):
            if val is None:
                legend_boxes.append(box)

    # Fit X axis
    x_coords = np.array([t.px for t in x_tick_candidates], dtype=float)
    x_vals = np.array([t.value for t in x_tick_candidates], dtype=float)
    x_slope, x_intercept, x_r2, x_inliers = _robust_linear_fit(x_coords, x_vals)
    x_ticks = [t for t, keep in zip(x_tick_candidates, x_inliers) if keep]
    x_ticks.sort(key=lambda t: t.px)

    # Fit Y axis
    y_coords = np.array([t.py for t in y_tick_candidates], dtype=float)
    y_vals = np.array([t.value for t in y_tick_candidates], dtype=float)
    y_slope, y_intercept, y_r2, y_inliers = _robust_linear_fit(y_coords, y_vals)
    y_ticks = [t for t, keep in zip(y_tick_candidates, y_inliers) if keep]
    y_ticks.sort(key=lambda t: t.py)

    x_label = " ".join(b.text for b in sorted(x_label_boxes, key=lambda b: b.cx))
    y_label = " ".join(b.text for b in sorted(y_label_boxes, key=lambda b: b.cy))

    x_cal = AxisCalibration(
        axis="x",
        label=x_label,
        scale="linear",
        ticks=x_ticks,
        slope=x_slope,
        intercept=x_intercept,
        r2=x_r2,
    )
    y_cal = AxisCalibration(
        axis="y",
        label=y_label,
        scale="linear",
        ticks=y_ticks,
        slope=y_slope,
        intercept=y_intercept,
        r2=y_r2,
    )
    extra_boxes = {
        "title": title_boxes,
        "legend": legend_boxes,
    }
    return x_cal, y_cal, extra_boxes
