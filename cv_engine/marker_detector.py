"""Discrete markers for linear paper charts, including grayscale and hollow symbols."""

import re

import numpy as np
from PIL import Image
from scipy import ndimage

from curve_segmenter import CurveSeries, DataPoint, LegendItem


def detect_markers(rgb, plot, x_cal, y_cal, boxes):
    hue = np.asarray(Image.fromarray(rgb).convert("HSV"))[:, :, 0].astype(int)
    colored = np.ptp(rgb, axis=2) > 65
    dark = rgb.max(axis=2) < 130
    gray = (rgb.min(axis=2) > 140) & (rgb.max(axis=2) < 236) & (np.ptp(rgb, axis=2) < 20)
    region = np.zeros_like(dark)
    region[plot.y_min : plot.y_max + 1, plot.x_min + 5 : plot.x_max] = True
    outline = rgb.mean(axis=2) < 165
    holes = ndimage.binary_fill_holes(outline) & ~outline
    legends, masks = [], []
    # Legend text may be outside an open frame or share a box with an axis tick.
    for box in sorted(boxes, key=lambda b: b.cy):
        text = re.sub(r"^(?:o |[-—©@®#•· ]+)", "", box.text)
        if box.x_min < plot.x_min:
            text = re.sub(r"^\d+[-•]+", "", text).strip()
        if not re.search(r"[a-zA-Z]{2}", text) or box.height > plot.height * 0.18:
            continue
        if (
            box.cx < plot.x_min
            or box.cy >= plot.y_max
            or box.height < 8
            or (box.confidence < 0.1 and box.cx < plot.x_max)
        ):
            continue
        if box.cy < plot.y_min and box.cx < plot.x_min + 0.65 * plot.width:
            continue
        left = int(box.x_min)
        if left < plot.x_min:
            left = int(box.x_max - box.width * len(text) / len(box.text))
        y0, y1 = int(box.y_min), round(box.y_max)
        x0 = max(plot.x_min + 3, int(left - 6 * box.height))
        x1 = left + (int(box.height * 1.5) if box.text.startswith(("o ", "•", "#")) else 0)
        patch = np.s_[y0:y1, x0:x1]
        ink = colored[patch]
        intensity = rgb[y0:y1, left : int(box.x_max)].min(axis=2)
        if box.cy > plot.y_min + 0.42 * plot.height and (ink.sum() < 12 or box.width < 4.2 * box.height):
            continue
        if ink.sum() >= 12:
            swatch = rgb[patch][ink]
            color = np.median(swatch, axis=0).astype(int).tolist()
            tone = np.bincount(hue[patch][ink]).argmax()
            delta = abs(hue - tone)
            mask = colored & (np.minimum(delta, 256 - delta) < 18)
        elif (
            left > plot.x_max
            or box.cy < plot.y_min
            or box.x_min < plot.x_min
            or dark[patch].sum() > box.height**2 * 0.35
        ):
            if box.text.startswith("o ") or (
                left > plot.x_max and holes[y0:y1, x0 : left + int(1.5 * box.height)].sum() >= 15
            ):
                # White interiors surrounded by the dark outline of an open marker.
                # OCR may fold a ring and its line into a leading digit and dash.
                text = re.sub(r"^[0-9][-–—]+\s+", "", text)
                mask = holes
                color = [255] * 3
            elif np.median(intensity[intensity < 220]) > 100:
                color, mask = [190] * 3, gray
            else:
                color, mask = [30] * 3, dark
        elif legends and abs(left - legends[-1].bbox[0]) < box.height and y0 - legends[-1].bbox[3] < box.height:
            legends[-1].label += " " + text
            legends[-1].bbox[3] = y1
            continue
        else:
            continue
        legends.append(LegendItem(text, color, [left, y0, int(box.x_max), y1]))
        masks.append(mask)
        if left <= plot.x_max:
            region[max(0, y0 - 3) : y1 + 3, x0 : int(box.x_max) + 3] = False

    series = []
    for legend, pixels in zip(legends, masks):
        # A colored marker can straddle the baseline.
        mask = pixels & region
        if max(legend.color_rgb) != min(legend.color_rgb):
            bottom = np.s_[plot.y_max + 1 : plot.y_max + 6, plot.x_min : plot.x_max]
            mask[bottom] = pixels[bottom]
            # Closed frames clip markers centred at either horizontal endpoint.
            for edge in (plot.x_min, plot.x_max):
                strip = np.s_[plot.y_min : plot.y_max, edge : edge + 6]
                mask[strip] = pixels[strip]
        centers = []
        if legend.color_rgb == [255] * 3:
            # Remove long spaces between curves before joining holes split by error bars.
            for rows, cols in ndimage.find_objects(ndimage.label(mask)[0]):
                if cols.stop - cols.start > 0.06 * plot.width:
                    mask[rows, cols] = False
            mask = ndimage.binary_closing(mask, np.ones((5, 5)))
            for rows, cols in ndimage.find_objects(ndimage.label(mask)[0]):
                width, height = cols.stop - cols.start, rows.stop - rows.start
                if width >= 5 and 0.4 * width <= height <= 1.6 * width:
                    centers.append(((cols.start + cols.stop - 1) / 2, (rows.start + rows.stop - 1) / 2))
        else:
            # Distance peaks measure filled symbol radii, suppressing strokes and error bars.
            dist = ndimage.distance_transform_edt(mask)
            radius = max(
                3.0 if dist.max() <= 5 else 3.5, (0.73 if np.ptp(legend.color_rgb) else 0.68) * dist.max()
            )
            peaks = (dist >= radius) & (dist == ndimage.maximum_filter(dist, size=13))
            for rows, cols in ndimage.find_objects(ndimage.label(peaks, np.ones((3, 3)))[0]):
                centers.append(((cols.start + cols.stop - 1) / 2, (rows.start + rows.stop - 1) / 2))
            # Large outlined markers have thin strokes but dense columns across the symbol.
            if dist.max() < 0.01 * plot.height and plot.height > 600 and np.ptp(legend.color_rgb):
                centers = []
                # Overlapping outlines can hide most of one color. Find candidate
                # columns jointly, then require local support in this hue.
                column_ink = (colored & region).sum(axis=0)
                dense = column_ink > 0.028 * plot.height
                groups = ndimage.binary_closing(dense, np.ones(max(3, int(0.025 * plot.height))))
                for (cols,) in ndimage.find_objects(ndimage.label(groups)[0]):
                    if cols.stop - cols.start < 0.004 * plot.height:
                        continue
                    # Center the group on the strongest shared vertical stroke.
                    density = column_ink[cols]
                    x = cols.start + float(np.mean(np.flatnonzero(density >= 0.8 * density.max())))
                    width = max(1, int(0.022 * plot.height))
                    counts = mask[:, max(0, round(x) - width) : round(x) + width + 1].sum(axis=1)
                    mass = ndimage.uniform_filter1d(counts.astype(float), 2 * width + 1)
                    if mass.max() > 0.19 * width:
                        near_peak = abs(np.arange(len(mass)) - mass.argmax()) <= width
                        rows = np.flatnonzero(near_peak & (mass >= 0.97 * mass.max()))
                        centers.append((x, float(rows.mean())))
            elif pixels is dark and centers:
                # Look for an exposed rim near a filled marker of another color.
                # Require a visible arc, never copy a fully hidden point.
                r = round(dist.max())
                for other in series:
                    if not np.ptp(other.color_rgb):
                        continue
                    for point in other.points:
                        x, y = round(point.x_px), round(point.y_px)
                        if any(abs(cx - x) <= r for cx, _ in centers):
                            continue
                        section = mask[:, max(0, x - r + 1) : x + r].sum(axis=1)
                        for sign in (-1, 1):
                            rows = y + sign * np.arange(r, 2 * r + 1)
                            rows = rows[(rows >= 0) & (rows < len(section))]
                            arc = rows[section[rows] >= r]
                            if len(arc) >= 2:
                                centers.append((x, int(arc[-1]) - sign * r))
                                break
            elif np.ptp(legend.color_rgb):
                # A marker clipped by the frame retains a wide vertical section.
                for edge in (plot.x_min, plot.x_max):
                    if any(abs(x - edge) <= 6 for x, _ in centers):
                        continue
                    band = mask[:, edge - 4 : edge + 5]
                    for (rows,) in ndimage.find_objects(ndimage.label(band.any(axis=1))[0]):
                        if 5 <= rows.stop - rows.start <= 3 * dist.max() and band[rows].sum() >= 12:
                            centers.append((edge, (rows.start + rows.stop - 1) / 2))
        if centers:
            points = [DataPoint(x_cal.px_to_val(x), y_cal.px_to_val(y), x, y) for x, y in sorted(centers)]
            series.append(
                CurveSeries(f"series_{len(series)}", legend.label, legend.color_rgb, "unknown", points, None)
            )
    return legends, series
