"""
Graph2Sci CV-Only Chart Data Extraction Pipeline.
Usage:
    python pipeline.py <image_path> [--out result.json] [--vis overlay.png]
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image, ImageDraw

from axis_calibrator import calibrate_axes, detect_plot_area, parse_numeric
from curve_segmenter import extract_legends, segment_and_extract_curves
from ocr_engine import OCREngine


def _split_axis_name_unit(label: str) -> tuple[str, str | None]:
    """Split 'Accuracy (%)' into name 'Accuracy' and unit '%'."""
    text = (label or "").strip()
    m = re.search(r"^(.*?)\s*[\(（]([^\)）]+)[\)）]\s*$", text)
    if m and m.group(1).strip() and not m.group(2).startswith("normalized "):
        return m.group(1).strip(), m.group(2).strip()
    return text, None


def _recover_rotated_ylabel(img_rgb: np.ndarray, plot, ocr: OCREngine, y_numbers) -> str:
    """Read a vertical y-axis title that the first OCR pass skipped.

    macOS Vision often misses text rotated 90 degrees. Crop the margin left of
    the y tick labels, rotate it upright, and OCR that crop.
    """
    h, w = img_rgb.shape[:2]
    x1 = max(int(plot.x_min * 0.55), plot.x_min - 46)
    if ocr.backend == "tesseract" and y_numbers:
        x1 = int(min((b.x_min for b in y_numbers if b.x_min > 0.35 * plot.x_min), default=x1)) - 3
    if x1 <= 4:
        return ""
    crop = Image.fromarray(img_rgb[:, :x1])
    # Drop the outer rows so the title band stays, then upscale for OCR.
    crop = crop.crop((0, max(0, int(plot.y_min) - 8), crop.width, min(h, int(plot.y_max) + 8)))
    upright = crop.rotate(-90, expand=True)
    upright = upright.resize((upright.width * 2, upright.height * 2), Image.Resampling.LANCZOS)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder) / "ylabel.png"
        upright.save(tmp)
        boxes = ocr.recognize(tmp)
    if ocr.backend == "tesseract":
        return " ".join(b.text for b in boxes)
    texts = []
    for b in sorted(boxes, key=lambda b: b.cx):
        t = b.text.strip()
        if not t:
            continue
        if parse_numeric(t) is not None:
            continue
        texts.append(t)
    return " ".join(texts).strip()


def extract_chart_data(
    image_path: str | Path,
    ocr_backend: str = "auto",
    num_curves: Optional[int] = None,
    markers: bool = False,
) -> Dict[str, Any]:
    """
    End-to-end CV pipeline:
      1. Load image
      2. Detect plot area bounding box
      3. Run OCR & classify ticks / labels / legends
      4. Calibrate linear X and Y axes
      5. Segment curves, match legends, and extract (x_val, y_val, x_px, y_px)
    """
    img_path = Path(image_path)
    img = Image.open(img_path).convert("RGB")
    img_rgb = np.array(img)
    h, w, _ = img_rgb.shape

    plot = detect_plot_area(img_rgb)
    ocr = OCREngine(backend=ocr_backend)
    ocr_boxes = ocr.recognize(img_path, plot_area=plot)

    # Re-read the left margin without the spine if full-frame OCR missed labels.
    y_numbers = [
        b
        for b in ocr_boxes
        if b.x_max <= plot.x_min + 20
        and plot.y_min - 10 <= b.cy <= plot.y_max + 10
        and parse_numeric(b.text) is not None
    ]
    if len({parse_numeric(b.text) for b in y_numbers}) < 3 and ocr.backend in ("vision", "tesseract"):
        size = min(h, w)
        left = max(0, plot.x_min - int(0.13 * size))
        crop = img.crop((left, 0, plot.x_min - int(0.02 * size), min(h, plot.y_max + int(0.04 * size))))
        padded = Image.new("RGB", (crop.width + 80, crop.height + 80), "white")
        padded.paste(crop, (40, 40))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ticks.png"
            padded.resize((2 * padded.width, 2 * padded.height)).save(path)
            for box in ocr.recognize(path):
                if parse_numeric(box.text) is None:
                    continue
                box.x_min, box.x_max = box.x_min / 2 + left - 40, box.x_max / 2 + left - 40
                box.y_min, box.y_max = box.y_min / 2 - 40, box.y_max / 2 - 40
                if all(abs(b.cy - box.cy) > box.height / 2 for b in y_numbers):
                    ocr_boxes.append(box)
                    y_numbers.append(box)

    x_cal, y_cal, extra_boxes = calibrate_axes(img_rgb, plot, ocr_boxes)
    if not y_cal.label.strip() or ocr.backend == "tesseract":
        recovered = _recover_rotated_ylabel(img_rgb, plot, ocr, y_numbers)
        if recovered:
            y_cal.label = recovered
    if markers:
        from marker_detector import detect_markers

        legends, series = detect_markers(img_rgb, plot, x_cal, y_cal, ocr_boxes)
    else:
        legends, exclusion_rects = extract_legends(img_rgb, plot, extra_boxes["legend"])
        series = segment_and_extract_curves(
            img_rgb,
            plot,
            x_cal,
            y_cal,
            legends,
            exclusion_rects,
            num_curves=num_curves,
        )

    title = " ".join(b.text for b in sorted(extra_boxes["title"], key=lambda b: (b.cy, b.cx)))

    if markers:
        title = " ".join(
            b.text
            for b in extra_boxes["title"]
            if len(b.text) > 1 and b.text.lower() != "n.s." and all(b.text != lg.label for lg in legends)
        )

    def _axis_public(cal) -> Dict[str, Any]:
        name, unit = _split_axis_name_unit(cal.label)
        data = cal.to_dict()
        data["name"] = name
        data["unit"] = unit
        return data

    x_public = _axis_public(x_cal)
    y_public = _axis_public(y_cal)

    return {
        "schema_version": "1.0",
        "chart_type": "line",
        "source": "cv_path",
        "image_path": str(img_path),
        "image_size": {"width": w, "height": h},
        "title": title,
        "plot_area": plot.to_dict(),
        "x_axis": {
            "name": x_public["name"],
            "unit": x_public["unit"],
            "scale": x_cal.scale,
        },
        "y_axis": {
            "name": y_public["name"],
            "unit": y_public["unit"],
            "scale": y_cal.scale,
        },
        "axes": {
            "x": x_public,
            "y": y_public,
        },
        "legends": [{"label": lg.label, "color_rgb": lg.color_rgb, "bbox": lg.bbox} for lg in legends],
        "series": [s.to_dict() for s in series],
    }


def render_reprojection_overlay(image_path: str | Path, result: Dict[str, Any], out_path: str | Path) -> None:
    """
    Reproject extracted (x_val, y_val) back onto the original image using the
    calibrated mapping to visually verify geometric consistency.
    """
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    pa = result["plot_area"]
    draw.rectangle([pa["x_min"], pa["y_min"], pa["x_max"], pa["y_max"]], outline=(0, 200, 0), width=2)

    xm = result["axes"]["x"]["mapping"]
    ym = result["axes"]["y"]["mapping"]

    for s in result["series"]:
        r, g, b = s["color_rgb"]
        # Draw high-contrast ring at reprojected coordinates
        for pt in s["points"]:
            xv = pt.get("x", pt.get("x_val"))
            yv = pt.get("y", pt.get("y_val"))
            px = (xv - xm["intercept"]) / xm["slope"]
            py = (yv - ym["intercept"]) / ym["slope"]
            rad = 6
            draw.ellipse([px - rad, py - rad, px + rad, py + rad], outline=(0, 0, 0), width=2)
            draw.ellipse(
                [px - rad + 2, py - rad + 2, px + rad - 2, py + rad - 2], outline=(255, 255, 0), width=2
            )

    img.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Graph2Sci CV-Only Chart Data Extractor")
    parser.add_argument("image", help="Path to chart image")
    parser.add_argument("--out", help="Output JSON path", default=None)
    parser.add_argument("--vis", help="Optional reprojection overlay PNG path", default=None)
    parser.add_argument("--ocr", help="OCR backend (auto|vision|paddle|tesseract|easyocr)", default="auto")
    parser.add_argument("--num-curves", type=int, default=None, help="Optional curve count if no legend")
    parser.add_argument("--markers", action="store_true", help="Use discrete marker detection for paper charts")
    args = parser.parse_args()

    res = extract_chart_data(args.image, ocr_backend=args.ocr, num_curves=args.num_curves, markers=args.markers)
    json_str = json.dumps(res, ensure_ascii=False, indent=2)

    if args.out:
        Path(args.out).write_text(json_str, encoding="utf-8")
        print(f"Saved JSON to {args.out}")
    else:
        print(json_str)

    if args.vis:
        render_reprojection_overlay(args.image, res, args.vis)
        print(f"Saved reprojection overlay to {args.vis}")


if __name__ == "__main__":
    main()
