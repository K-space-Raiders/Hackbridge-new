"""
Axis detection, OCR tick matching, and pixel-to-value linear calibration.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np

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
    s = s.rstrip("-")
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

    # Refine to exact spine center if line is 1-3px thick
    return PlotArea(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _robust_linear_fit(coords: np.ndarray, values: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
    """
    RANSAC-style robust linear regression to reject stray OCR numbers
    (e.g., from titles or annotations).
    """
    n = len(coords)
    if n < 2:
        raise ValueError(f"Need at least 2 ticks to calibrate axis, got {n}")
    if n == 2:
        slope = (values[1] - values[0]) / (coords[1] - coords[0] + 1e-12)
        intercept = values[0] - slope * coords[0]
        return float(slope), float(intercept), 1.0, np.array([True, True])

    best_inliers = None
    best_score = -1
    val_range = max(float(values.max() - values.min()), 1e-6)
    tol = 0.03 * val_range

    for i in range(n):
        for j in range(i + 1, n):
            if abs(coords[j] - coords[i]) < 5:
                continue
            s = (values[j] - values[i]) / (coords[j] - coords[i])
            b = values[i] - s * coords[i]
            resid = np.abs(values - (s * coords + b))
            inliers = resid <= tol
            score = int(inliers.sum())
            if score > best_score:
                best_score = score
                best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < 2:
        best_inliers = np.ones(n, dtype=bool)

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
    gray = img_rgb.mean(axis=2)
    if axis == "x":
        c0 = max(plot.x_min, int(approx_coord) - search_radius)
        c1 = min(plot.x_max, int(approx_coord) + search_radius + 1)
        # Check just below and just above bottom spine
        strip = gray[max(0, plot.y_max - 4) : min(gray.shape[0], plot.y_max + 6), c0:c1]
        darkness = (255.0 - strip).mean(axis=0)
        if darkness.max() > 30:
            return float(c0 + int(np.argmax(darkness)))
    else:
        r0 = max(plot.y_min, int(approx_coord) - search_radius)
        r1 = min(plot.y_max, int(approx_coord) + search_radius + 1)
        strip = gray[r0:r1, max(0, plot.x_min - 6) : min(gray.shape[1], plot.x_min + 4)]
        darkness = (255.0 - strip).mean(axis=1)
        if darkness.max() > 30:
            return float(r0 + int(np.argmax(darkness)))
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

    for box in ocr_boxes:
        val = parse_numeric(box.text)
        # Below bottom spine -> X tick or X label
        if box.y_min >= plot.y_max - 5 and box.x_max >= plot.x_min - 20 and box.x_min <= plot.x_max + 20:
            if val is not None and box.y_min <= plot.y_max + 45:
                px = _refine_tick_position(img_rgb, plot, "x", box.cx)
                x_tick_candidates.append(AxisTick(value=val, px=px, py=float(plot.y_max), raw_text=box.text))
            elif not _looks_like_tick_fragment(box.text):
                x_label_boxes.append(box)
        # Left of left spine -> Y tick or Y label
        elif box.x_max <= plot.x_min + 8 and box.y_max >= plot.y_min - 20 and box.y_min <= plot.y_max + 20:
            if val is not None and box.x_max >= plot.x_min - 80:
                py = _refine_tick_position(img_rgb, plot, "y", box.cy)
                y_tick_candidates.append(AxisTick(value=val, px=float(plot.x_min), py=py, raw_text=box.text))
            elif not _looks_like_tick_fragment(box.text):
                y_label_boxes.append(box)
        # Above top spine -> Title
        elif box.y_max <= plot.y_min + 5:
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
