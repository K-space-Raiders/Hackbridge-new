"""
OCR Engine for Graph2Sci CV Pipeline.
Supports:
  - PaddleOCR / Tesseract / EasyOCR (server / Linux / Windows)
  - macOS Vision (when running outside sandbox)
  - BuiltinChartOCR (zero-dependency pure-Python template/NCC OCR fallback using
    matplotlib's bundled DejaVuSans font, guaranteed to work offline anywhere)
"""

from __future__ import annotations

import io
import json
import shutil
import platform
import subprocess
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage

from axis_calibrator_utils import find_font_path


@dataclass
class OCRBox:
    text: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    confidence: float = 1.0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    def to_dict(self) -> dict:
        return asdict(self)


class BuiltinChartOCR:
    """
    Pure-Python template-matching OCR for scientific chart ticks and legends.
    Uses DejaVuSans (bundled with matplotlib) to build normalized character templates.
    """

    NUMERIC_CHARS = "0123456789.-+%"
    ALPHA_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-+/%()"
    TMPL_H = 24
    TMPL_W = 16

    def __init__(self) -> None:
        self.font_path = find_font_path()
        self.num_templates = self._build_templates(self.NUMERIC_CHARS)
        self.all_templates = self._build_templates(self.ALPHA_CHARS)

    def _render_char(self, ch: str, size: int = 48) -> np.ndarray:
        font = ImageFont.truetype(self.font_path, size)
        canvas = Image.new("L", (size * 2, size * 2), 255)
        draw = ImageDraw.Draw(canvas)
        draw.text((size // 2, size // 2), ch, fill=0, font=font)
        arr = 255.0 - np.array(canvas, dtype=float)
        ys, xs = np.where(arr > 40)
        if len(xs) == 0:
            return np.zeros((self.TMPL_H, self.TMPL_W), dtype=float)
        crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        return self._normalize_patch(crop)

    @classmethod
    def _normalize_patch(cls, patch: np.ndarray) -> np.ndarray:
        """Resize character patch to (TMPL_H, TMPL_W) while preserving aspect ratio via padding."""
        h, w = patch.shape
        if h == 0 or w == 0:
            return np.zeros((cls.TMPL_H, cls.TMPL_W), dtype=float)
        scale = min(cls.TMPL_H / h, cls.TMPL_W / w)
        nh = max(1, int(round(h * scale)))
        nw = max(1, int(round(w * scale)))
        pil_img = Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8)).resize(
            (nw, nh), Image.Resampling.BILINEAR
        )
        resized = np.array(pil_img, dtype=float)
        out = np.zeros((cls.TMPL_H, cls.TMPL_W), dtype=float)
        y0 = (cls.TMPL_H - nh) // 2
        x0 = (cls.TMPL_W - nw) // 2
        out[y0 : y0 + nh, x0 : x0 + nw] = resized
        norm = np.linalg.norm(out)
        return out / norm if norm > 1e-6 else out

    def _build_templates(self, charset: str) -> Dict[str, np.ndarray]:
        return {ch: self._render_char(ch) for ch in charset}

    def _classify_char(self, patch: np.ndarray, numeric_only: bool = True) -> Tuple[str, float]:
        h, w = patch.shape
        # Fast geometric check for decimal point or minus sign
        if h <= 4 and w <= 4:
            return ".", 0.90
        if w >= 2.2 * h and h <= 5:
            return "-", 0.90

        vec = self._normalize_patch(patch)
        templates = self.num_templates if numeric_only else self.all_templates
        best_ch = "?"
        best_score = -1.0
        for ch, tmpl in templates.items():
            # Penalize extreme aspect-ratio mismatch for '.' and '-'
            if ch == "." and h > 6 and w > 6:
                continue
            score = float(np.sum(vec * tmpl))
            if score > best_score:
                best_score = score
                best_ch = ch
        return best_ch, best_score

    def _extract_word_boxes(
        self,
        dark_mask: np.ndarray,
        gray: np.ndarray,
        offset_x: int,
        offset_y: int,
        numeric_only: bool = True,
    ) -> List[OCRBox]:
        labeled, n = ndimage.label(dark_mask, structure=np.ones((3, 3)))
        if n == 0:
            return []

        objs = ndimage.find_objects(labeled)
        char_boxes = []
        for idx, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            ys, xs = sl
            h = ys.stop - ys.start
            w = xs.stop - xs.start
            # Filter noise and huge lines
            if h < 2 or w < 2 or h > 45 or w > 45:
                continue
            area = int((labeled[ys, xs] == idx).sum())
            if area < 4:
                continue
            char_boxes.append((xs.start, ys.start, xs.stop, ys.stop))

        if not char_boxes:
            return []

        # Group characters into horizontal words/numbers on the same line
        char_boxes.sort(key=lambda b: (b[1], b[0]))
        lines: List[List[Tuple[int, int, int, int]]] = []
        for cb in char_boxes:
            cy = 0.5 * (cb[1] + cb[3])
            placed = False
            for line in lines:
                l_cy = np.mean([0.5 * (x[1] + x[3]) for x in line])
                if abs(cy - l_cy) <= 10:
                    line.append(cb)
                    placed = True
                    break
            if not placed:
                lines.append([cb])

        words: List[OCRBox] = []
        for line in lines:
            line.sort(key=lambda b: b[0])
            cur_group = [line[0]]
            for cb in line[1:]:
                prev = cur_group[-1]
                gap = cb[0] - prev[2]
                # Merge characters within same word/number; split on wider spaces
                if gap <= 8:
                    cur_group.append(cb)
                else:
                    words.append(self._decode_group(cur_group, gray, offset_x, offset_y, numeric_only))
                    cur_group = [cb]
            words.append(self._decode_group(cur_group, gray, offset_x, offset_y, numeric_only))
        return [w for w in words if w.text]

    def _decode_group(
        self,
        group: List[Tuple[int, int, int, int]],
        gray: np.ndarray,
        offset_x: int,
        offset_y: int,
        numeric_only: bool,
    ) -> OCRBox:
        # Merge overlapping/split vertical pieces (e.g. 'i' dot)
        merged: List[Tuple[int, int, int, int]] = []
        for x0, y0, x1, y1 in group:
            if merged and x0 <= merged[-1][2] - 1 and (x1 - x0) < 6:
                px0, py0, px1, py1 = merged[-1]
                merged[-1] = (min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1))
            else:
                merged.append((x0, y0, x1, y1))

        chars = []
        confs = []
        for x0, y0, x1, y1 in merged:
            patch = 255.0 - gray[y0:y1, x0:x1]
            ch, sc = self._classify_char(patch, numeric_only=numeric_only)
            chars.append(ch)
            confs.append(sc)

        gx0 = min(b[0] for b in group) + offset_x
        gy0 = min(b[1] for b in group) + offset_y
        gx1 = max(b[2] for b in group) + offset_x
        gy1 = max(b[3] for b in group) + offset_y
        return OCRBox(
            text="".join(chars),
            x_min=float(gx0),
            y_min=float(gy0),
            x_max=float(gx1),
            y_max=float(gy1),
            confidence=float(np.mean(confs)) if confs else 0.0,
        )

    def recognize(self, image_path: str | Path, plot_area=None) -> List[OCRBox]:
        img = Image.open(image_path).convert("RGB")
        arr = np.array(img)
        gray = arr.mean(axis=2)
        h, w = gray.shape
        dark = (gray < 155) & ((arr.max(axis=2) - arr.min(axis=2)) < 45)

        if plot_area is None:
            return self._extract_word_boxes(dark, gray, 0, 0, numeric_only=False)

        boxes: List[OCRBox] = []
        # 1. Left of plot_area -> Y ticks
        x_left_end = max(0, plot_area.x_min - 3)
        if x_left_end > 10:
            y0 = max(0, plot_area.y_min - 15)
            y1 = min(h, plot_area.y_max + 15)
            boxes.extend(
                self._extract_word_boxes(
                    dark[y0:y1, 0:x_left_end], gray[y0:y1, 0:x_left_end], 0, y0, numeric_only=True
                )
            )

        # 2. Below plot_area -> X ticks
        y_bot_start = min(h, plot_area.y_max + 4)
        if h - y_bot_start > 10:
            x0 = max(0, plot_area.x_min - 20)
            x1 = min(w, plot_area.x_max + 20)
            boxes.extend(
                self._extract_word_boxes(
                    dark[y_bot_start:h, x0:x1], gray[y_bot_start:h, x0:x1], x0, y_bot_start, numeric_only=True
                )
            )

        # 3. Inside plot_area -> Legend text candidates (only dark text near colored swatches)
        px0, py0 = plot_area.x_min + 4, plot_area.y_min + 4
        px1, py1 = plot_area.x_max - 4, plot_area.y_max - 4
        if px1 > px0 and py1 > py0:
            boxes.extend(
                self._extract_word_boxes(
                    dark[py0:py1, px0:px1], gray[py0:py1, px0:px1], px0, py0, numeric_only=False
                )
            )

        return boxes


_SWIFT_VISION_SCRIPT = r"""
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count > 1 else { exit(1) }
let imagePath = CommandLine.arguments[1]
let imageURL = URL(fileURLWithPath: imagePath)
guard let image = NSImage(contentsOf: imageURL),
      let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(1) }

let width = Double(cgImage.width)
let height = Double(cgImage.height)
var results: [[String: Any]] = []
let request = VNRecognizeTextRequest { request, _ in
    guard let observations = request.results as? [VNRecognizedTextObservation] else { return }
    for obs in observations {
        guard let candidate = obs.topCandidates(1).first else { continue }
        let box = obs.boundingBox
        results.append([
            "text": candidate.string,
            "x_min": box.origin.x * width,
            "y_min": (1.0 - box.origin.y - box.size.height) * height,
            "x_max": (box.origin.x + box.size.width) * width,
            "y_max": (1.0 - box.origin.y) * height,
            "confidence": Double(candidate.confidence)
        ])
    }
}
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
try handler.perform([request])
let data = try JSONSerialization.data(withJSONObject: results, options: [])
if let jsonStr = String(data: data, encoding: .utf8) { print(jsonStr) }
"""


class OCREngine:
    """Unified OCR wrapper with automatic backend selection and builtin fallback."""

    def __init__(self, backend: str = "auto"):
        self.backend = self._resolve_backend(backend)
        self._paddle = None
        self._easyocr = None
        self._builtin = None

    @staticmethod
    def _resolve_backend(backend: str) -> str:
        if backend != "auto":
            return backend
        for mod, name in [
            ("paddleocr", "paddle"),
            ("easyocr", "easyocr"),
        ]:
            try:
                __import__(mod)
                return name
            except ImportError:
                continue
        if platform.system() == "Darwin":
            return "vision"
        return "tesseract" if shutil.which("tesseract") else "builtin"

    def recognize(self, image_path: str | Path, plot_area=None) -> List[OCRBox]:
        image_path = str(Path(image_path).resolve())
        if self.backend == "vision":
            try:
                return self._run_vision(image_path)
            except Exception:
                # Fallback gracefully to BuiltinChartOCR (e.g. inside sandboxed subprocess)
                return self._run_builtin(image_path, plot_area)
        if self.backend == "paddle":
            return self._run_paddle(image_path)
        if self.backend == "tesseract":
            return self._run_tesseract(image_path, plot_area)
        if self.backend == "easyocr":
            return self._run_easyocr(image_path)
        if self.backend == "builtin":
            return self._run_builtin(image_path, plot_area)
        raise ValueError(f"Unknown OCR backend: {self.backend}")

    def _run_builtin(self, image_path: str, plot_area=None) -> List[OCRBox]:
        if self._builtin is None:
            self._builtin = BuiltinChartOCR()
        return self._builtin.recognize(image_path, plot_area=plot_area)

    def _run_vision(self, image_path: str) -> List[OCRBox]:
        with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False) as tf:
            tf.write(_SWIFT_VISION_SCRIPT)
            script_path = tf.name
        try:
            proc = subprocess.run(
                ["swift", script_path, image_path],
                capture_output=True,
                text=True,
                check=True,
            )
            raw = json.loads(proc.stdout.strip() or "[]")
            return [
                OCRBox(
                    text=item["text"].strip(),
                    x_min=float(item["x_min"]),
                    y_min=float(item["y_min"]),
                    x_max=float(item["x_max"]),
                    y_max=float(item["y_max"]),
                    confidence=float(item.get("confidence", 1.0)),
                )
                for item in raw
                if item["text"].strip()
            ]
        finally:
            Path(script_path).unlink(missing_ok=True)

    def _run_paddle(self, image_path: str) -> List[OCRBox]:
        if self._paddle is None:
            from paddleocr import PaddleOCR

            self._paddle = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        res = self._paddle.ocr(image_path, cls=True)
        boxes: List[OCRBox] = []
        if not res or not res[0]:
            return boxes
        for line in res[0]:
            pts, (txt, conf) = line
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            boxes.append(
                OCRBox(
                    text=str(txt).strip(),
                    x_min=min(xs),
                    y_min=min(ys),
                    x_max=max(xs),
                    y_max=max(ys),
                    confidence=float(conf),
                )
            )
        return boxes

    def _run_tesseract(self, image_path: str, plot) -> List[OCRBox]:
        # Use the executable directly so Python bindings are not needed.
        rgb = np.array(Image.open(image_path).convert("RGB"))
        gray = rgb.max(axis=2)
        if plot:
            # Suppress colored strokes and the two spines adjoining the labels.
            gray[np.ptp(rgb, axis=2) > 55] = 255
            x, y = plot.x_min, plot.y_max
            gray[plot.y_min - 3 : y + 5, x - 4 : x + 4] = 255
            gray[y - 4 : y + 10, x - 5 : plot.x_max + 3] = 255
        image = Image.fromarray(gray)
        buf = io.BytesIO()
        image.resize((image.width * 2, image.height * 2)).save(buf, format="PNG")
        args = ["tesseract", "stdin", "stdout", "--psm", "11" if plot else "6", "tsv"]
        result = subprocess.run(args, input=buf.getvalue(), capture_output=True, check=True)
        boxes = []
        previous = None
        for line in result.stdout.decode().splitlines()[1:]:
            fields = line.split("\t", 11)
            if fields[0] != "5" or not fields[11].strip():
                continue
            text = fields[11].strip()
            x, y, w, h = [int(v) / 2 for v in fields[6:10]]
            line_id = fields[1:5]
            # Keep adjacent legend words together and numeric ticks separate.
            if (
                previous == line_id
                and not text[0].isdigit()
                and not boxes[-1].text[0].isdigit()
                and h < 2 * boxes[-1].height
                and x - boxes[-1].x_max < 1.5 * h
            ):
                box = boxes[-1]
                box.text += " " + text
                box.x_max = x + w
                box.y_min = min(box.y_min, y)
                box.y_max = max(box.y_max, y + h)
            else:
                boxes.append(OCRBox(text, x, y, x + w, y + h, float(fields[10]) / 100))
            previous = line_id
        # Re-read low-confidence single words beside a swatch without the axes.
        if plot:
            for box in boxes:
                if box.confidence >= 0.65 or not box.text.isalpha() or box.width < 2 * box.height:
                    continue
                left, top = int(box.x_min), int(box.y_min)
                margin = round(box.height / 6)
                if (
                    left < plot.x_min
                    or not (
                        np.ptp(rgb[top : round(box.y_max), max(0, left - 4 * margin) : left], axis=2) > 65
                    ).any()
                ):
                    continue
                word = Image.fromarray(rgb).crop(
                    (left - margin, top - margin, round(box.x_max) + margin, round(box.y_max) + margin)
                )
                buf = io.BytesIO()
                ImageOps.expand(word, 12, "white").save(buf, format="PNG")
                reread = subprocess.run(
                    ["tesseract", "stdin", "stdout", "--psm", "7"],
                    input=buf.getvalue(),
                    capture_output=True,
                    check=True,
                )
                token = reread.stdout.decode().strip()
                if token.isalnum():
                    box.text = token
        return boxes

    def _run_easyocr(self, image_path: str) -> List[OCRBox]:
        if self._easyocr is None:
            import easyocr

            self._easyocr = easyocr.Reader(["en"], gpu=False)
        res = self._easyocr.readtext(image_path)
        boxes: List[OCRBox] = []
        for pts, txt, conf in res:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            boxes.append(
                OCRBox(
                    text=str(txt).strip(),
                    x_min=min(xs),
                    y_min=min(ys),
                    x_max=max(xs),
                    y_max=max(ys),
                    confidence=float(conf),
                )
            )
        return boxes
