"""Extract marked points from a linear line chart with a vision-language model."""

import argparse
import json
import math
from pathlib import Path
import re
import sys

DEFAULT_MODEL = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
PROMPT = """Read this 2D line chart with linear axes. Return only one JSON object
with this structure:
{
  "chart_type": "line",
  "x_axis": {"name": null, "unit": null, "scale": "linear"},
  "y_axis": {"name": null, "unit": null, "scale": "linear"},
  "series": [{"name": null, "points": [{"x": null, "y": null}]}]
}
Use the axis labels and legend in the image. If an axis has a unit in
parentheses or brackets, copy that unit into its "unit" field and remove it
from "name". For example, "Voltage (mV)" has name "Voltage" and unit "mV".
Use null when no unit is shown. List each visible marked data point once in its own series,
in increasing x order. Follow the grid and ticks to read the coordinates.
Use JSON numbers (without unit symbols) or null for unreadable values.
Do not interpolate between markers or assume data outside the plot.
Use an empty series array if there is no readable linear line chart.
Do not include Markdown, explanations, or any other keys."""


MARKER_PROMPT = """Digitize the marker centres in this single-panel two-dimensional line plot.
Use the tick spacing as a ruler. Recover BOTH coordinates of each marker,
estimating values between tick labels if needed. The printed tick labels
only calibrate the axes. They do not determine which x coordinates to output.
Read each coloured or styled line as one series. A wrapped legend label
belongs to the same series if it has only one associated legend symbol.
Use the centre of a marker, ignoring the error-bar caps, statistical
brackets and stars. Do not add points where there is no visible marker.
Return one JSON object, with no prose, matching this example of structure:
{"chart_type":"line","x_axis":{"name":"Distance","unit":"m","scale":"linear"},"y_axis":{"name":"Speed","unit":"m/s","scale":"linear"},"series":[{"name":"Red line","points":[{"x":2.5,"y":14.2}]}]}
Replace all example labels and numbers with estimates from this image.
Use null for the unit if no unit appears. Use null for a coordinate only
if it cannot be estimated from the marker position and surrounding ticks."""


def object_field(value, required_keys, location):
    if not isinstance(value, dict) or not required_keys <= value.keys():
        raise ValueError(f"{location} must contain {', '.join(sorted(required_keys))}")
    return value


def nullable_text(value, location):
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{location} must be a non-empty string or null")
    return value


def nullable_number(value, location):
    if value is None or type(value) is int:
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError(f"{location} must be a finite JSON number or null")


def parse_prediction(raw):
    """Validate and project a model response onto the chart interface."""
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?```", text, re.I | re.S)
    if fence:
        text = fence.group(1)

    chart = object_field(
        json.loads(text), {"chart_type", "x_axis", "y_axis", "series"}, "chart"
    )
    if chart["chart_type"] != "line" or not isinstance(chart["series"], list):
        raise ValueError("expected chart_type 'line' and a series array")

    result = {"chart_type": "line"}
    for key in ("x_axis", "y_axis"):
        axis = object_field(chart[key], {"name", "unit", "scale"}, key)
        if axis["scale"] != "linear":
            raise ValueError(f"{key}.scale must be 'linear'")
        name = nullable_text(axis["name"], f"{key}.name")
        unit = nullable_text(axis["unit"], f"{key}.unit")
        if name is not None and unit is None:
            percent_label = re.fullmatch(r"(.+?)\s*(?:\(\s*%\s*\)|\[\s*%\s*\])", name.strip())
            if percent_label:
                name = percent_label.group(1).rstrip()
                unit = "%"
        result[key] = {"name": name, "unit": unit, "scale": "linear"}

    result["series"] = []
    for index, value in enumerate(chart["series"]):
        location = f"series[{index}]"
        series = object_field(value, {"name", "points"}, location)
        if not isinstance(series["points"], list):
            raise ValueError(f"{location}.points must be an array")

        points = []
        for point_index, value in enumerate(series["points"]):
            point_location = f"{location}.points[{point_index}]"
            point = object_field(value, {"x", "y"}, point_location)
            points.append({
                "x": nullable_number(point["x"], f"{point_location}.x"),
                "y": nullable_number(point["y"], f"{point_location}.y"),
            })
        result["series"].append({
            "name": nullable_text(series["name"], f"{location}.name"),
            "points": points,
        })
    return result


def load_predictor(model_path, max_tokens, min_image_side=0, prompt_style="baseline"):
    from PIL import Image
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    model, processor = load(model_path)
    config = load_config(model_path)
    instruction = MARKER_PROMPT if prompt_style == "markers" else PROMPT
    prompt = apply_chat_template(processor, config, instruction, num_images=1)

    def transcribe(image, text):
        formatted = apply_chat_template(processor, config, text, num_images=1)
        return generate(
            model, processor, formatted, image=[image],
            max_tokens=64, temperature=0.0, verbose=False,
        ).text

    def predict(image_path, calibration=None):
        if calibration is not None:
            from .geometry import digitize
            chart, legend = digitize(image_path, calibration, transcribe)
            chart["legend_replies"] = legend
            return json.dumps(chart, ensure_ascii=False, allow_nan=False)
        image = str(image_path)
        if min_image_side:
            with Image.open(image_path) as original:
                width, height = original.size
                short_side = min(width, height)
                if short_side < min_image_side:
                    scale = min_image_side / short_side
                    size = (round(width * scale), round(height * scale))
                    image = original.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        generation = generate(
            model, processor, prompt, image=[image],
            max_tokens=max_tokens, temperature=0.0, verbose=False,
        )
        return generation.text

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--image", type=Path, help="Local chart image")
    sources.add_argument("--replay", type=Path, help="Validate previously saved model text")
    parser.add_argument("--calibration", type=Path, help="JSON with visible plot, axis and legend annotations")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model ID or local directory")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--prompt-style", choices=("baseline", "markers"), default="baseline")
    parser.add_argument("--min-image-side", type=int, default=0, help="Upscale small images to this short side")
    parser.add_argument("--raw-output", type=Path, help="Save model text before validation")
    parser.add_argument("--output", type=Path, help="Write chart JSON to this file")
    args = parser.parse_args()

    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.min_image_side < 0:
        parser.error("--min-image-side must be nonnegative")
    if args.calibration is not None and (args.image is None or args.min_image_side):
        parser.error("--calibration requires --image at its original size")
    source = args.image or args.replay
    paths = [path.resolve() for path in (source, args.calibration, args.raw_output, args.output) if path]
    if len(paths) != len(set(paths)):
        parser.error("input, raw output and JSON output must be distinct paths")
    try:
        if not source.is_file():
            raise ValueError(f"input file not found: {source}")
        if args.replay:
            raw = args.replay.read_text(encoding="utf-8")
        else:
            predict = load_predictor(
                args.model, args.max_tokens, args.min_image_side, args.prompt_style
            )
            calibration = None
            if args.calibration is not None:
                calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
                if not isinstance(calibration, dict):
                    raise ValueError("calibration must be a JSON object")
            raw = predict(args.image, calibration)
        if args.raw_output:
            args.raw_output.write_text(raw, encoding="utf-8")
        result = json.dumps(parse_prediction(raw), ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            print(result)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Chart extraction failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
