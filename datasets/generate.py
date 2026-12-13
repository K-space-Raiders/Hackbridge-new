"""Generate reproducible, labeled line-chart datasets for Graph2Sci."""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import random
from typing import Any


CONDITIONS = ("clean", "compression", "occlusion", "crossing", "combined")
SPLITS = ("train", "validation", "test")
MARKERS = ("o", "s", "^", "D", "v", "P")
LINESTYLES = ("-", "--", "-.", ":")
PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf")
SCHEMA_VERSION = "1.0"


def _split_counts(count: int) -> dict[str, int]:
    train = int(count * 0.70)
    validation = int(count * 0.15)
    return {
        "train": train,
        "validation": validation,
        "test": count - train - validation,
    }


def _make_values(
    rng: random.Random, series_count: int, point_count: int, crossing: bool
) -> tuple[list[float], list[list[float]]]:
    x_values = [round(100 * i / (point_count - 1), 3) for i in range(point_count)]
    curves: list[list[float]] = []
    for series_index in range(series_count):
        phase = rng.uniform(-0.12, 0.12)
        if crossing:
            phase += 2 * math.pi * series_index / series_count
            values = [
                50 + 32 * math.sin(2 * math.pi * x / 100 + phase)
                + 2.5 * math.sin(4 * math.pi * (x / 100) + series_index)
                for x in x_values
            ]
        else:
            baseline = 18 + 21 * series_index
            slope = rng.uniform(-5, 8)
            values = [
                baseline + slope * (x / 100)
                + 4 * math.sin(2 * math.pi * x / 100 + phase)
                + rng.uniform(-1.0, 1.0)
                for x in x_values
            ]
        curves.append([round(min(94.0, max(6.0, y)), 3) for y in values])
    return x_values, curves


def _make_occlusions(
    rng: random.Random, axis_box: tuple[float, float, float, float]
) -> list[dict[str, float]]:
    left, top, right, bottom = axis_box
    boxes: list[dict[str, float]] = []
    for _ in range(rng.randint(1, 3)):
        width = rng.uniform(0.08, 0.18) * (right - left)
        height = rng.uniform(0.06, 0.16) * (bottom - top)
        x0 = rng.uniform(left, max(left, right - width))
        y0 = rng.uniform(top, max(top, bottom - height))
        boxes.append(
            {
                "x0_px": round(x0, 2),
                "y0_px": round(y0, 2),
                "x1_px": round(x0 + width, 2),
                "y1_px": round(y0 + height, 2),
            }
        )
    return boxes


def _render_sample(
    folder: Path,
    sample_id: str,
    condition: str,
    rng: random.Random,
    width: int,
    height: int,
) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw

    folder.mkdir(parents=True, exist_ok=True)
    crossing = condition in {"crossing", "combined"}
    compressed = condition in {"compression", "combined"}
    occluded = condition in {"occlusion", "combined"}
    series_count = rng.randint(2, 4)
    point_count = rng.randint(5, 9)
    x_values, y_values = _make_values(rng, series_count, point_count, crossing)

    dpi = 100
    figure = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    axes = figure.add_axes((0.14, 0.16, 0.80, 0.70))
    axes.set_xlim(0, 100)
    axes.set_ylim(0, 100)
    axes.set_xticks([0, 20, 40, 60, 80, 100])
    axes.set_yticks([0, 20, 40, 60, 80, 100])
    axes.set_xlabel("Sample size (n)")
    axes.set_ylabel("Accuracy (%)")
    axes.set_title("Synthetic scientific result")
    axes.grid(True, linestyle=":", linewidth=0.8, alpha=0.45)

    names = [f"Method {chr(ord('A') + i)}" for i in range(series_count)]
    styles: list[dict[str, Any]] = []
    for index, (name, ys) in enumerate(zip(names, y_values)):
        color = PALETTE[index % len(PALETTE)]
        linestyle = LINESTYLES[(index + rng.randrange(len(LINESTYLES))) % len(LINESTYLES)]
        marker = MARKERS[index % len(MARKERS)]
        axes.plot(
            x_values,
            ys,
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=1.8,
            markersize=5,
            label=name,
        )
        styles.append(
            {
                "color": color,
                "line_style": {
                    "-": "solid",
                    "--": "dashed",
                    "-.": "dashdot",
                    ":": "dotted",
                }[linestyle],
                "marker": marker,
            }
        )
    axes.legend(loc="best", fontsize=8)
    figure.canvas.draw()

    # Matplotlib's display origin is bottom-left; CV output uses top-left pixels.
    points_by_series: list[list[dict[str, Any]]] = []
    for ys in y_values:
        points: list[dict[str, Any]] = []
        for x_value, y_value in zip(x_values, ys):
            px, py_from_bottom = axes.transData.transform((x_value, y_value))
            points.append(
                {
                    "x": x_value,
                    "y": y_value,
                    "x_px": round(float(px), 3),
                    "y_px": round(float(height - py_from_bottom), 3),
                }
            )
        points_by_series.append(points)

    image_path = folder / "chart.png"
    figure.savefig(image_path, dpi=dpi, facecolor="white")
    axis_bbox = axes.get_window_extent()
    occlusion_boxes = (
        _make_occlusions(
            rng,
            (
                float(axis_bbox.x0),
                float(height - axis_bbox.y1),
                float(axis_bbox.x1),
                float(height - axis_bbox.y0),
            ),
        )
        if occluded
        else []
    )
    plt.close(figure)

    compression_quality: int | None = None
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if occlusion_boxes:
        draw = ImageDraw.Draw(image)
        for box in occlusion_boxes:
            draw.rectangle(
                (
                    box["x0_px"],
                    box["y0_px"],
                    box["x1_px"],
                    box["y1_px"],
                ),
                fill=(255, 255, 255),
            )
    if compressed:
        compression_quality = rng.choice((28, 38, 52, 66))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=compression_quality, optimize=True)
        buffer.seek(0)
        with Image.open(buffer) as jpeg:
            image = jpeg.convert("RGB")
    image.save(image_path, format="PNG")

    expected: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "chart_type": "line",
        "image_path": "chart.png",
        "image_size": {"width": width, "height": height},
        "x_axis": {
            "name": "Sample size",
            "unit": "n",
            "scale": "linear",
            "value_range": [0, 100],
        },
        "y_axis": {
            "name": "Accuracy",
            "unit": "%",
            "scale": "linear",
            "value_range": [0, 100],
        },
        "series": [
            {
                "name": name,
                "style": style,
                "points": points,
            }
            for name, style, points in zip(names, styles, points_by_series)
        ],
        "conditions": {
            "difficulty": condition,
            "crossing": crossing,
            "compressed": compressed,
            "compression_quality": compression_quality,
            "occluded": occluded,
            "occlusions": occlusion_boxes,
            "series_count": series_count,
            "points_per_series": point_count,
        },
    }
    (folder / "expected.json").write_text(
        json.dumps(expected, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return expected


def generate_dataset(
    output: str | Path,
    count: int = 60,
    seed: int = 42,
    width: int = 800,
    height: int = 560,
    conditions: tuple[str, ...] = CONDITIONS,
) -> dict[str, Any]:
    """Create train/validation/test cases and a deterministic JSONL manifest."""
    if count < 1:
        raise ValueError("count must be positive")
    if width < 320 or height < 240:
        raise ValueError("image dimensions must be at least 320x240")
    if not conditions or any(condition not in CONDITIONS for condition in conditions):
        raise ValueError(f"conditions must be chosen from {', '.join(CONDITIONS)}")
    try:
        import matplotlib  # noqa: F401
        import PIL  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "chart rendering needs matplotlib and Pillow; install datasets/requirements.txt"
        ) from exc

    root = Path(output)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"output directory must be empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    split_counts = _split_counts(count)
    rng = random.Random(seed)
    manifest: list[dict[str, Any]] = []
    for split in SPLITS:
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for split_index in range(split_counts[split]):
            sample_id = f"{split}_{split_index:05d}"
            condition = conditions[split_index % len(conditions)]
            sample_rng = random.Random(rng.getrandbits(64))
            record = _render_sample(
                split_dir / sample_id,
                sample_id,
                condition,
                sample_rng,
                width,
                height,
            )
            manifest.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "sample_id": sample_id,
                    "split": split,
                    "image_path": f"{split}/{sample_id}/chart.png",
                    "label_path": f"{split}/{sample_id}/expected.json",
                    "conditions": record["conditions"],
                }
            )

    manifest_path = root / "manifest.jsonl"
    manifest_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in manifest
        ),
        encoding="utf-8",
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "sample_count": count,
        "splits": split_counts,
        "conditions": list(conditions),
        "manifest": manifest_path.name,
    }
    (root / "dataset.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=560)
    parser.add_argument(
        "--condition",
        action="append",
        choices=CONDITIONS,
        help="Condition to include; repeat to select several (default: all)",
    )
    args = parser.parse_args()
    try:
        summary = generate_dataset(
            args.output,
            count=args.count,
            seed=args.seed,
            width=args.width,
            height=args.height,
            conditions=tuple(args.condition or CONDITIONS),
        )
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
