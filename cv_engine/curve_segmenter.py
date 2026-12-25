"""
Curve segmentation, legend-color matching, marker detection, and
pixel-to-data extraction for Graph2Sci CV Pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans

from axis_calibrator import AxisCalibration, PlotArea
from ocr_engine import OCRBox


@dataclass
class LegendItem:
    label: str
    color_rgb: List[int]
    bbox: List[float]


@dataclass
class DataPoint:
    x_val: float
    y_val: float
    x_px: float
    y_px: float


@dataclass
class CurveSeries:
    series_id: str
    legend_label: str
    color_rgb: List[int]
    line_style: str
    points: List[DataPoint]
    confidence: Optional[float]

    def to_dict(self) -> dict:
        return {
            "series_id": self.series_id,
            "name": self.legend_label,
            "legend_label": self.legend_label,
            "color_rgb": self.color_rgb,
            "line_style": self.line_style,
            "confidence": round(self.confidence, 4) if self.confidence is not None else None,
            "points": [
                {
                    "x": round(p.x_val, 4),
                    "y": round(p.y_val, 4),
                    "x_val": round(p.x_val, 4),
                    "y_val": round(p.y_val, 4),
                    "x_px": round(p.x_px, 2),
                    "y_px": round(p.y_px, 2),
                }
                for p in self.points
            ],
        }


def _is_colored_pixel(rgb: np.ndarray, min_chroma: int = 28, max_brightness: int = 238) -> np.ndarray:
    """Boolean mask of non-white, non-black, non-gray colored pixels."""
    c_max = rgb.max(axis=-1).astype(np.int16)
    c_min = rgb.min(axis=-1).astype(np.int16)
    chroma = c_max - c_min
    return (chroma >= min_chroma) & (c_min <= max_brightness) & (c_max >= 35)



def _clean_legend_label(text: str) -> str:
    """Drop legend-handle glyphs that OCR prepends, such as '- Paper A'."""
    return text.strip().lstrip("-–—−|·• ").strip()


def extract_legends(
    img_rgb: np.ndarray,
    plot: PlotArea,
    legend_boxes: List[OCRBox],
) -> Tuple[List[LegendItem], List[Tuple[int, int, int, int]]]:
    """
    Match each legend OCR box inside the plot area to its colored swatch on the left.
    Returns (legends, exclusion_rects) where exclusion_rects cover the legend area
    so swatches/text are masked out during curve segmentation.
    """
    h, w, _ = img_rgb.shape
    legends: List[LegendItem] = []
    exclusion_rects: List[Tuple[int, int, int, int]] = []

    for box in legend_boxes:
        if box.width < 10 or box.height < 8 or len(box.text.strip(".- ")) < 2:
            continue
        # Swatch is typically 5..55 px to the left of the legend text.
        # Some OCR boxes swallow the leading handle ("- Paper A"), so also
        # look inside the left part of the text box when the left side is empty.
        sx0 = max(plot.x_min + 2, int(box.x_min - 55))
        sx1 = max(sx0 + 1, int(box.x_min - 2))
        sy0 = max(plot.y_min + 2, int(box.y_min - 2))
        sy1 = min(plot.y_max - 2, int(box.y_max + 2))

        patch = img_rgb[sy0:sy1, sx0:sx1]
        mask = _is_colored_pixel(patch, min_chroma=25) if patch.size else np.zeros((0, 0), dtype=bool)
        if int(mask.sum()) < 5:
            ix0 = max(plot.x_min + 2, int(box.x_min))
            ix1 = min(plot.x_max - 2, int(box.x_min + max(28, 0.42 * box.width)))
            if ix1 > ix0:
                inner = img_rgb[sy0:sy1, ix0:ix1]
                imask = _is_colored_pixel(inner, min_chroma=25) if inner.size else np.zeros((0, 0), dtype=bool)
                if int(imask.sum()) >= 5:
                    patch, mask = inner, imask
                    sx0, sx1 = ix0, ix1
        label = _clean_legend_label(box.text)
        if mask.sum() >= 5 and len(label) >= 1:
            rgb_median = np.median(patch[mask], axis=0).astype(int).tolist()
            # Deduplicate by color similarity, keeping longer/cleaner label
            dup = False
            for idx, existing in enumerate(legends):
                if np.linalg.norm(np.array(existing.color_rgb) - np.array(rgb_median)) < 35:
                    dup = True
                    if len(label) > len(existing.label):
                        legends[idx] = LegendItem(
                            label=label,
                            color_rgb=rgb_median,
                            bbox=[round(box.x_min, 1), round(box.y_min, 1), round(box.x_max, 1), round(box.y_max, 1)],
                        )
                    break
            if not dup:
                legends.append(
                    LegendItem(
                        label=label,
                        color_rgb=rgb_median,
                        bbox=[round(box.x_min, 1), round(box.y_min, 1), round(box.x_max, 1), round(box.y_max, 1)],
                    )
                )
            exclusion_rects.append((sx0 - 4, sy0 - 4, int(box.x_max) + 6, sy1 + 4))

    if exclusion_rects:
        # Also merge into a single outer legend box if multiple items are stacked
        lx0 = min(r[0] for r in exclusion_rects)
        ly0 = min(r[1] for r in exclusion_rects)
        lx1 = max(r[2] for r in exclusion_rects)
        ly1 = max(r[3] for r in exclusion_rects)
        exclusion_rects.append((lx0, ly0, lx1, ly1))

    return legends, exclusion_rects


def _detect_line_style(mask: np.ndarray) -> str:
    """Estimate whether a segmented curve mask is solid or dashed."""
    col_has_px = mask.any(axis=0)
    active_cols = np.where(col_has_px)[0]
    if len(active_cols) < 10:
        return "unknown"
    span = active_cols[-1] - active_cols[0] + 1
    fill_ratio = len(active_cols) / max(span, 1)
    # Count gaps >= 3 px wide inside the active span
    sub = col_has_px[active_cols[0] : active_cols[-1] + 1]
    gaps = 0
    in_gap = False
    gap_len = 0
    for val in sub:
        if not val:
            gap_len += 1
            if gap_len >= 3 and not in_gap:
                gaps += 1
                in_gap = True
        else:
            gap_len = 0
            in_gap = False
    if fill_ratio < 0.82 and gaps >= 3:
        return "dashed"
    return "solid"


def _extract_points_from_mask(
    mask: np.ndarray,
    plot: PlotArea,
    x_cal: AxisCalibration,
    y_cal: AxisCalibration,
) -> Tuple[List[DataPoint], float]:
    """
    Extract data points from a single curve's binary mask (cropped to plot_area).
    Prioritizes explicit marker blobs (detected via thickness peaks or connected components);
    falls back to regular sampling along the curve centerline.
    """
    col_counts = mask.sum(axis=0)
    active_cols = np.where(col_counts > 0)[0]
    if len(active_cols) < 3:
        return [], 0.0

    nonzero_counts = col_counts[active_cols]
    median_thickness = float(np.median(nonzero_counts))

    # Detect marker columns: significantly thicker than the line stroke
    marker_thresh = max(median_thickness * 1.45, median_thickness + 2.5)
    marker_cols = col_counts >= marker_thresh

    points: List[DataPoint] = []
    used_markers = False

    if marker_cols.sum() >= 4:
        # Group contiguous marker columns into blobs
        labeled, n_blobs = ndimage.label(marker_cols)
        blob_points: List[DataPoint] = []
        for b_id in range(1, n_blobs + 1):
            cols = np.where(labeled == b_id)[0]
            if len(cols) < 2:
                continue
            sub_mask = mask[:, cols]
            ys, xs = np.where(sub_mask)
            if len(xs) == 0:
                continue
            x_px = float(plot.x_min + cols[0] + xs.mean())
            y_px = float(plot.y_min + ys.mean())
            blob_points.append(
                DataPoint(
                    x_val=x_cal.px_to_val(x_px),
                    y_val=y_cal.px_to_val(y_px),
                    x_px=x_px,
                    y_px=y_px,
                )
            )
        if len(blob_points) >= 2:
            points = blob_points
            used_markers = True

    if not used_markers:
        # Fallback: sample at X-axis tick positions if inside curve span, or 10 uniform samples
        x_start_px = plot.x_min + int(active_cols[0])
        x_end_px = plot.x_min + int(active_cols[-1])

        sample_xs: List[int] = []
        tick_xs = [int(round(t.px)) for t in x_cal.ticks if x_start_px - 3 <= t.px <= x_end_px + 3]
        if len(tick_xs) >= 3:
            sample_xs = tick_xs
        else:
            sample_xs = np.linspace(x_start_px, x_end_px, num=min(12, max(4, len(active_cols) // 15))).astype(int).tolist()

        for sx in sample_xs:
            local_c = sx - plot.x_min
            c0 = max(0, local_c - 2)
            c1 = min(mask.shape[1], local_c + 3)
            ys, _ = np.where(mask[:, c0:c1])
            if len(ys) == 0:
                continue
            x_px = float(sx)
            y_px = float(plot.y_min + np.median(ys))
            points.append(
                DataPoint(
                    x_val=x_cal.px_to_val(x_px),
                    y_val=y_cal.px_to_val(y_px),
                    x_px=x_px,
                    y_px=y_px,
                )
            )

    points.sort(key=lambda p: p.x_px)
    conf = 0.90 if used_markers else 0.72
    if x_cal.r2 < 0.98 or y_cal.r2 < 0.98:
        conf *= 0.85
    return points, conf


def segment_and_extract_curves(
    img_rgb: np.ndarray,
    plot: PlotArea,
    x_cal: AxisCalibration,
    y_cal: AxisCalibration,
    legends: List[LegendItem],
    exclusion_rects: List[Tuple[int, int, int, int]],
    num_curves: Optional[int] = None,
) -> List[CurveSeries]:
    """
    Segment colored curves inside the plot area, match to legend colors,
    and extract calibrated data points.
    """
    pad = 3
    y0, y1 = plot.y_min + pad, plot.y_max - pad
    x0, x1 = plot.x_min + pad, plot.x_max - pad
    roi = img_rgb[y0:y1, x0:x1].copy()

    # Mask out legend boxes
    for rx0, ry0, rx1, ry1 in exclusion_rects:
        lx0 = max(0, rx0 - x0)
        ly0 = max(0, ry0 - y0)
        lx1 = min(roi.shape[1], rx1 - x0)
        ly1 = min(roi.shape[0], ry1 - y0)
        if lx1 > lx0 and ly1 > ly0:
            roi[ly0:ly1, lx0:lx1] = 255

    colored_mask = _is_colored_pixel(roi, min_chroma=28)
    ys, xs = np.where(colored_mask)
    if len(xs) < 20:
        return []

    pixels_rgb = roi[ys, xs].astype(float)
    series_list: List[CurveSeries] = []

    if legends:
        legend_colors = np.array([lg.color_rgb for lg in legends], dtype=float)
        # Assign each pixel to nearest legend color
        dists = np.linalg.norm(pixels_rgb[:, None, :] - legend_colors[None, :, :], axis=2)
        nearest_idx = np.argmin(dists, axis=1)
        min_dist = dists[np.arange(len(pixels_rgb)), nearest_idx]
        valid = min_dist <= 95.0

        for idx, lg in enumerate(legends):
            sel = valid & (nearest_idx == idx)
            if sel.sum() < 15:
                continue
            curve_mask = np.zeros(roi.shape[:2], dtype=bool)
            curve_mask[ys[sel], xs[sel]] = True
            # Remove tiny isolated specks
            curve_mask = ndimage.binary_opening(curve_mask, structure=np.ones((2, 2))) | curve_mask
            pts, conf = _extract_points_from_mask(curve_mask, PlotArea(x0, y0, x1, y1), x_cal, y_cal)
            if pts:
                series_list.append(
                    CurveSeries(
                        series_id=f"series_{idx}",
                        legend_label=lg.label,
                        color_rgb=lg.color_rgb,
                        line_style=_detect_line_style(curve_mask),
                        points=pts,
                        confidence=conf,
                    )
                )
    else:
        # Unsupervised color clustering when no legend is detected
        k = num_curves or 2
        k = min(k, max(1, len(pixels_rgb) // 30))
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(pixels_rgb)
        for idx in range(k):
            sel = labels == idx
            if sel.sum() < 15:
                continue
            curve_mask = np.zeros(roi.shape[:2], dtype=bool)
            curve_mask[ys[sel], xs[sel]] = True
            pts, conf = _extract_points_from_mask(curve_mask, PlotArea(x0, y0, x1, y1), x_cal, y_cal)
            if pts:
                center_rgb = np.clip(km.cluster_centers_[idx], 0, 255).astype(int).tolist()
                series_list.append(
                    CurveSeries(
                        series_id=f"series_{idx}",
                        legend_label=f"unknown_{idx}",
                        color_rgb=center_rgb,
                        line_style=_detect_line_style(curve_mask),
                        points=pts,
                        confidence=conf * 0.9,
                    )
                )

    return series_list
