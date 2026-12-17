"""Compare CV, VLM, fusion, or ablation predictions against chart ground truth."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any


UNMATCHED_COST = 0.46
SERIES_MATCH_LIMIT = 2 * UNMATCHED_COST
X_TOLERANCE_FRACTION = 0.01
Y_TOLERANCE_FRACTION = 0.05


def _number(value: Any) -> float | None:
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    return float(value)


def _label(series: dict[str, Any]) -> str | None:
    for key in ("name", "label", "legend_label"):
        value = series.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _point_xy(point: dict[str, Any]) -> tuple[float | None, float | None]:
    x = _number(point.get("x", point.get("x_val")))
    y = _number(point.get("y", point.get("y_val")))
    return x, y


def _normalize_axis(chart: dict[str, Any], key: str) -> dict[str, Any]:
    axis = chart.get(key, {})
    if not isinstance(axis, dict):
        raise ValueError(f"{key} must be a JSON object")
    normalized = dict(axis)
    for field in ("name", "unit"):
        value = normalized.get(field)
        if isinstance(value, str) and not value.strip():
            # The CV extractor emits "" when OCR cannot read a label; the
            # shared chart contract uses null for an unreadable value.
            normalized[field] = None
    return normalized


def normalize_chart(chart: Any, sample_id: str) -> dict[str, Any]:
    """Accept the VLM JSON contract and the CV pipeline's current aliases."""
    if not isinstance(chart, dict):
        raise ValueError("chart result must be a JSON object")
    series = chart.get("series")
    if not isinstance(series, list):
        raise ValueError("chart result needs a series array")
    normalized = []
    for index, raw_series in enumerate(series):
        if not isinstance(raw_series, dict) or not isinstance(raw_series.get("points"), list):
            raise ValueError(f"series[{index}] needs a points array")
        points = []
        for point_index, raw_point in enumerate(raw_series["points"]):
            if not isinstance(raw_point, dict):
                raise ValueError(f"series[{index}].points[{point_index}] must be an object")
            x, y = _point_xy(raw_point)
            points.append(
                {
                    "x": x,
                    "y": y,
                    "x_px": _number(raw_point.get("x_px")),
                    "y_px": _number(raw_point.get("y_px")),
                }
            )
        normalized.append(
            {
                "name": _label(raw_series),
                "style": {
                    **(
                        raw_series.get("style", {})
                        if isinstance(raw_series.get("style"), dict)
                        else {}
                    ),
                    **(
                        {"line_style": raw_series["line_style"]}
                        if isinstance(raw_series.get("line_style"), str)
                        else {}
                    ),
                    **(
                        {"color_rgb": raw_series["color_rgb"]}
                        if isinstance(raw_series.get("color_rgb"), list)
                        else {}
                    ),
                },
                "points": points,
            }
        )
    return {
        "sample_id": chart.get("sample_id", sample_id),
        "chart_type": chart.get("chart_type", "line"),
        "x_axis": _normalize_axis(chart, "x_axis"),
        "y_axis": _normalize_axis(chart, "y_axis"),
        "conditions": chart.get("conditions", {}),
        "series": normalized,
    }


def _valid_points(series: dict[str, Any]) -> list[tuple[float, float]]:
    points = [
        (point["x"], point["y"])
        for point in series["points"]
        if point["x"] is not None and point["y"] is not None
    ]
    return sorted(points)


def _valid_point_records(series: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(
        (
            point
            for point in series["points"]
            if point["x"] is not None and point["y"] is not None
        ),
        key=lambda point: (point["x"], point["y"]),
    )


def _interpolate(points: list[tuple[float, float]], x: float) -> float | None:
    if not points or x < points[0][0] or x > points[-1][0]:
        return None
    if x == points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return (y0 + y1) / 2
            fraction = (x - x0) / (x1 - x0)
            return y0 + fraction * (y1 - y0)
    return None


def _text_similarity(left: str | None, right: str | None) -> float:
    if not left or not right:
        return 0.5
    canonical = lambda value: re.sub(r"\s+", " ", value.casefold()).strip()
    return SequenceMatcher(None, canonical(left), canonical(right)).ratio()


def _series_cost(
    truth: dict[str, Any],
    prediction: dict[str, Any],
    x_span: float,
    y_span: float,
) -> float:
    truth_points = _valid_points(truth)
    pred_points = _valid_points(prediction)
    if not truth_points or not pred_points:
        return SERIES_MATCH_LIMIT + 0.1
    else:
        low = max(truth_points[0][0], pred_points[0][0])
        high = min(truth_points[-1][0], pred_points[-1][0])
        if high <= low:
            geometry_cost = 1.0
        else:
            errors = []
            for step in range(33):
                x = low + (high - low) * step / 32
                truth_y = _interpolate(truth_points, x)
                pred_y = _interpolate(pred_points, x)
                if truth_y is not None and pred_y is not None:
                    errors.append(abs(truth_y - pred_y) / y_span)
            overlap = (high - low) / max(
                truth_points[-1][0] - truth_points[0][0], x_span * 0.05
            )
            geometry_cost = (
                statistics.fmean(errors) if errors else 1.0
            ) + 0.25 * max(0.0, 1.0 - overlap)
            geometry_cost = min(1.0, geometry_cost)
    name_cost = 1.0 - _text_similarity(_label(truth), _label(prediction))
    truth_style = truth.get("style", {})
    pred_style = prediction.get("style", {})
    style_costs = []
    truth_line = truth_style.get("line_style")
    pred_line = pred_style.get("line_style")
    if truth_line and pred_line:
        style_costs.append(0.0 if truth_line == pred_line else 1.0)
    rgb_truth = _color_rgb(truth_style.get("color", truth_style.get("color_rgb")))
    rgb_pred = _color_rgb(pred_style.get("color", pred_style.get("color_rgb")))
    if rgb_truth is not None and rgb_pred is not None:
        style_costs.append(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(rgb_truth, rgb_pred)))
            / math.sqrt(3 * 255**2)
        )
    style_cost = statistics.fmean(style_costs) if style_costs else 0.5
    return 0.75 * geometry_cost + 0.15 * name_cost + 0.10 * style_cost


def _color_rgb(value: Any) -> tuple[float, float, float] | None:
    if isinstance(value, list) and len(value) == 3:
        channels = [_number(channel) for channel in value]
        if all(channel is not None and 0 <= channel <= 255 for channel in channels):
            return tuple(channels)  # type: ignore[return-value]
    if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return tuple(int(value[index : index + 2], 16) for index in (1, 3, 5))
    return None


def _hungarian(costs: list[list[float]]) -> list[tuple[int, int]]:
    """Minimum-cost assignment for a square matrix, O(n^3), without SciPy."""
    n = len(costs)
    if not n:
        return []
    if any(len(row) != n for row in costs):
        raise ValueError("assignment matrix must be square")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        min_values = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                current = costs[i0 - 1][j - 1] - u[i0] - v[j]
                if current < min_values[j]:
                    min_values[j] = current
                    way[j] = j0
                if min_values[j] < delta:
                    delta = min_values[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    min_values[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return [(p[j] - 1, j - 1) for j in range(1, n + 1)]


def match_series(
    truth_series: list[dict[str, Any]],
    predicted_series: list[dict[str, Any]],
    *,
    strategy: str = "name",
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Match series globally, defaulting to exact legend names like the main scorer."""
    if strategy not in {"name", "geometry"}:
        raise ValueError("series matching strategy must be 'name' or 'geometry'")
    truth_points = [point for series in truth_series for point in _valid_points(series)]
    if not truth_points:
        truth_points = [(0.0, 0.0), (1.0, 1.0)]
    x_values, y_values = zip(*truth_points)
    x_span = max(max(x_values) - min(x_values), 1e-9)
    y_span = max(max(y_values) - min(y_values), 1e-9)
    truth_count = len(truth_series)
    pred_count = len(predicted_series)
    if not truth_count or not pred_count:
        return [], list(range(truth_count)), list(range(pred_count))

    # Dummy rows/columns make both missing and spurious series explicit.
    size = truth_count + pred_count
    matrix = [[0.0] * size for _ in range(size)]
    for i in range(truth_count):
        for j in range(pred_count):
            cost = _series_cost(
                truth_series[i], predicted_series[j], x_span, y_span
            )
            if strategy == "name":
                if (
                    _label(truth_series[i]) is None
                    or _label(truth_series[i]) != _label(predicted_series[j])
                ):
                    cost = SERIES_MATCH_LIMIT + 1.0
                else:
                    # Exact labels identify the curve even when its coordinates
                    # are badly read or entirely unreadable, matching main's
                    # name-first scoring behavior.
                    cost = min(cost, UNMATCHED_COST - 1e-6)
            matrix[i][j] = cost
        for j in range(pred_count, size):
            matrix[i][j] = UNMATCHED_COST
    for i in range(truth_count, size):
        for j in range(pred_count):
            matrix[i][j] = UNMATCHED_COST
        for j in range(pred_count, size):
            matrix[i][j] = 0.0

    assignments = _hungarian(matrix)
    matches = []
    for i, j in assignments:
        if (
            i < truth_count
            and j < pred_count
            and matrix[i][j] < SERIES_MATCH_LIMIT
            and (
                strategy == "geometry"
                or (
                    _label(truth_series[i]) is not None
                    and _label(truth_series[i]) == _label(predicted_series[j])
                )
            )
        ):
            matches.append((i, j, matrix[i][j]))
    used_truth = {i for i, _, _ in matches}
    used_pred = {j for _, j, _ in matches}
    return (
        sorted(matches),
        [i for i in range(truth_count) if i not in used_truth],
        [j for j in range(pred_count) if j not in used_pred],
    )


def _align_points(
    truth: list[tuple[float, float]],
    prediction: list[tuple[float, float]],
    x_tolerance: float,
) -> list[tuple[int, int]]:
    """Monotone sequence alignment by x, avoiding greedy point reuse."""
    n, m = len(truth), len(prediction)
    gap = 0.60
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * gap
        back[i][0] = "truth"
    for j in range(1, m + 1):
        dp[0][j] = j * gap
        back[0][j] = "prediction"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            x_cost = abs(truth[i - 1][0] - prediction[j - 1][0]) / max(x_tolerance, 1e-9)
            if x_cost > 1.0:
                x_cost = math.inf
            options = (
                (dp[i - 1][j - 1] + x_cost, "match"),
                (dp[i - 1][j] + gap, "truth"),
                (dp[i][j - 1] + gap, "prediction"),
            )
            dp[i][j], back[i][j] = min(options, key=lambda item: item[0])
    pairs = []
    i, j = n, m
    while i or j:
        step = back[i][j]
        if step == "match":
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif step == "truth":
            i -= 1
        elif step == "prediction":
            j -= 1
        else:
            break
    return list(reversed(pairs))


def _numeric_span(chart: dict[str, Any], coordinate: str) -> float:
    axis = chart.get("x_axis" if coordinate == "x" else "y_axis", {})
    value_range = axis.get("value_range") if isinstance(axis, dict) else None
    if (
        isinstance(value_range, list)
        and len(value_range) == 2
        and all(_number(value) is not None for value in value_range)
    ):
        span = abs(float(value_range[1]) - float(value_range[0]))
        if span > 0:
            return span
    values = [
        point[coordinate]
        for series in chart["series"]
        for point in series["points"]
        if point[coordinate] is not None
    ]
    return max(max(values) - min(values), 1e-9) if values else 1.0


def read_calibration_tolerances(path: Path) -> tuple[float, float]:
    """Read the project-standard 1% x / 5% y tolerances from tick anchors."""
    calibration = json.loads(path.read_text(encoding="utf-8"))
    tolerances = []
    for axis_name, fraction in (
        ("x_axis", X_TOLERANCE_FRACTION),
        ("y_axis", Y_TOLERANCE_FRACTION),
    ):
        axis = calibration.get(axis_name)
        ticks = axis.get("ticks") if isinstance(axis, dict) else None
        if not isinstance(ticks, list) or len(ticks) < 2:
            raise ValueError(f"{axis_name}.ticks needs at least two [pixel, value] anchors")
        values = []
        for tick in ticks:
            if not isinstance(tick, list) or len(tick) != 2:
                raise ValueError(f"{axis_name}.ticks entries must be [pixel, value]")
            value = _number(tick[1])
            if value is None:
                raise ValueError(f"{axis_name}.ticks values must be finite numbers")
            values.append(value)
        span = max(values) - min(values)
        if span <= 0:
            raise ValueError(f"{axis_name}.ticks needs a nonzero value span")
        tolerances.append(span * fraction)
    return tolerances[0], tolerances[1]


def score_sample(
    truth: dict[str, Any],
    prediction: dict[str, Any],
    sample_id: str,
    tolerances: tuple[float, float] | None = None,
    series_matching: str = "name",
) -> dict[str, Any]:
    truth = normalize_chart(truth, sample_id)
    prediction = normalize_chart(prediction, sample_id)
    x_span = _numeric_span(truth, "x")
    y_span = _numeric_span(truth, "y")
    x_tolerance, y_tolerance = tolerances or (
        x_span * X_TOLERANCE_FRACTION,
        y_span * Y_TOLERANCE_FRACTION,
    )
    matches, missing_series, extra_series = match_series(
        truth["series"], prediction["series"], strategy=series_matching
    )

    expected_points = sum(len(_valid_points(series)) for series in truth["series"])
    # Count every emitted point, including unreadable null-valued predictions.
    predicted_points = sum(len(series["points"]) for series in prediction["series"])
    aligned: list[dict[str, Any]] = []
    pixel_errors = []
    label_matches = 0
    for truth_index, prediction_index, cost in matches:
        truth_series = truth["series"][truth_index]
        pred_series = prediction["series"][prediction_index]
        if (
            _label(truth_series) is not None
            and _label(truth_series).casefold() == (_label(pred_series) or "").casefold()
        ):
            label_matches += 1
        truth_points = _valid_points(truth_series)
        pred_points = _valid_points(pred_series)
        point_pairs = _align_points(truth_points, pred_points, x_tolerance)
        point_errors = []
        for truth_point_index, pred_point_index in point_pairs:
            tx, ty = truth_points[truth_point_index]
            px, py = pred_points[pred_point_index]
            x_error = abs(tx - px)
            y_error = abs(ty - py)
            point_errors.append((x_error, y_error))
        truth_records = _valid_point_records(truth_series)
        pred_records = _valid_point_records(pred_series)
        for truth_point_index, pred_point_index in point_pairs:
            truth_record = truth_records[truth_point_index]
            pred_record = pred_records[pred_point_index]
            tx_px = truth_record.get("x_px")
            ty_px = truth_record.get("y_px")
            px_px = pred_record.get("x_px")
            py_px = pred_record.get("y_px")
            if None not in (tx_px, ty_px, px_px, py_px):
                pixel_errors.append(
                    math.hypot(tx_px - px_px, ty_px - py_px)
                )
        aligned.append(
            {
                "truth_series": _label(truth_series),
                "predicted_series": _label(pred_series),
                "trajectory_cost": round(cost, 6),
                "aligned_points": len(point_pairs),
                "mean_x_error": round(statistics.fmean(e[0] for e in point_errors), 6)
                if point_errors
                else None,
                "mean_y_error": round(statistics.fmean(e[1] for e in point_errors), 6)
                if point_errors
                else None,
            }
        )

    truth_lookup = [_valid_points(series) for series in truth["series"]]
    pred_lookup = [_valid_points(series) for series in prediction["series"]]
    all_errors = []
    within = 0
    for truth_index, prediction_index, _ in matches:
        truth_points = truth_lookup[truth_index]
        pred_points = pred_lookup[prediction_index]
        for truth_point_index, pred_point_index in _align_points(
            truth_points, pred_points, x_tolerance
        ):
            tx, ty = truth_points[truth_point_index]
            px, py = pred_points[pred_point_index]
            dx, dy = abs(tx - px), abs(ty - py)
            all_errors.append((dx, dy))
            if dx <= x_tolerance and dy <= y_tolerance:
                within += 1

    matched_points = len(all_errors)
    precision = within / predicted_points if predicted_points else 0.0
    recall = within / expected_points if expected_points else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    axis_matches = {}
    for axis_name in ("x_axis", "y_axis"):
        actual_axis = prediction.get(axis_name, {})
        expected_axis = truth.get(axis_name, {})
        axis_matches[axis_name] = {
            field: actual_axis.get(field) == expected_axis.get(field)
            for field in ("name", "unit", "scale")
        }
    return {
        "sample_id": sample_id,
        "status": "ok",
        "series_matching": series_matching,
        "conditions": truth.get("conditions", {}),
        "expected_series": len(truth["series"]),
        "predicted_series": len(prediction["series"]),
        "matched_series": len(matches),
        "series_label_matches": label_matches,
        "series_label_accuracy": label_matches / len(matches) if matches else None,
        "missing_series": [_label(truth["series"][i]) for i in missing_series],
        "extra_series": [_label(prediction["series"][i]) for i in extra_series],
        "expected_points": expected_points,
        "predicted_points": predicted_points,
        "matched_points": matched_points,
        "within_tolerance": within,
        "unrecovered_points": max(0, expected_points - within),
        "unmatched_predictions": max(0, predicted_points - matched_points),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "x_tolerance": x_tolerance,
        "y_tolerance": y_tolerance,
        "mean_x_error": statistics.fmean(error[0] for error in all_errors)
        if all_errors
        else None,
        "mean_y_error": statistics.fmean(error[1] for error in all_errors)
        if all_errors
        else None,
        "normalized_y_mae": (
            statistics.fmean(error[1] for error in all_errors) / y_span
            if all_errors
            else None
        ),
        "mean_pixel_reprojection_error_px": statistics.fmean(pixel_errors)
        if pixel_errors
        else None,
        "axis_matches": axis_matches,
        "series_alignment": aligned,
    }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_predictions(folder: Path) -> dict[str, Any]:
    if folder.is_file():
        if folder.suffix.lower() == ".jsonl":
            loaded: dict[str, Any] = {}
            for line_number, line in enumerate(
                folder.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"{folder}:{line_number}: expected a JSON object")
                sample_id = record.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id:
                    raise ValueError(f"{folder}:{line_number}: missing sample_id")
                if sample_id in loaded:
                    raise ValueError(f"{folder}:{line_number}: duplicate sample_id {sample_id}")
                loaded[sample_id] = record
            return loaded
        record = _load_json(folder)
        if not isinstance(record, dict):
            raise ValueError(f"{folder}: expected a JSON object")
        sample_id = record.get("sample_id", folder.stem)
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{folder}: sample_id must be a non-empty string")
        return {sample_id: record}
    if not folder.is_dir():
        raise ValueError(f"prediction path not found: {folder}")
    loaded = {}
    for path in sorted(folder.rglob("*.json")):
        if path.name in {"report.json", "dataset.json"}:
            continue
        try:
            record = _load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(record, dict) or not isinstance(record.get("series"), list):
            continue
        sample_id = record.get("sample_id", path.stem)
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{path}: sample_id must be a non-empty string")
        if sample_id in loaded:
            raise ValueError(f"{path}: duplicate sample_id {sample_id}")
        loaded[sample_id] = record
    return loaded


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    expected = sum(row["expected_points"] for row in rows)
    predicted = sum(row["predicted_points"] for row in rows)
    within = sum(row["within_tolerance"] for row in rows)
    precision = within / predicted if predicted else 0.0
    recall = within / expected if expected else 0.0
    axis_fields = ("name", "unit", "scale")
    axis_summary = {}
    for axis_name in ("x_axis", "y_axis"):
        checked = [
            row["axis_matches"][axis_name][field]
            for row in rows
            if row.get("status") == "ok" and "axis_matches" in row
            for field in axis_fields
        ]
        axis_summary[axis_name] = {
            "fields_matched": sum(checked),
            "fields_checked": len(checked),
            "accuracy": sum(checked) / len(checked) if checked else None,
        }
    label_checked = sum(row.get("matched_series", 0) for row in rows)
    label_correct = sum(row.get("series_label_matches", 0) for row in rows)
    pixel_errors = [
        row["mean_pixel_reprojection_error_px"]
        for row in rows
        if row.get("mean_pixel_reprojection_error_px") is not None
    ]
    return {
        "samples": len(rows),
        "expected_series": sum(row.get("expected_series", 0) for row in rows),
        "predicted_series": sum(row.get("predicted_series", 0) for row in rows),
        "matched_series": sum(row.get("matched_series", 0) for row in rows),
        "missing_series": sum(len(row.get("missing_series", [])) for row in rows),
        "extra_series": sum(len(row.get("extra_series", [])) for row in rows),
        "expected_points": expected,
        "predicted_points": predicted,
        "matched_points": sum(row["matched_points"] for row in rows),
        "within_tolerance": within,
        "unrecovered_points": sum(row["unrecovered_points"] for row in rows),
        "unmatched_predictions": sum(row["unmatched_predictions"] for row in rows),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "mean_x_error": _mean(
            [row["mean_x_error"] for row in rows if row["mean_x_error"] is not None]
        ),
        "mean_y_error": _mean(
            [row["mean_y_error"] for row in rows if row["mean_y_error"] is not None]
        ),
        "normalized_y_mae": _mean(
            [
                row["normalized_y_mae"]
                for row in rows
                if row["normalized_y_mae"] is not None
            ]
        ),
        "mean_pixel_reprojection_error_px": _mean(pixel_errors),
        "series_label_accuracy": label_correct / label_checked
        if label_checked
        else None,
        "axis_field_accuracy": axis_summary,
    }


def _condition_groups(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        conditions = row.get("conditions") or {}
        difficulty = conditions.get("difficulty", "unknown")
        groups.setdefault(difficulty, []).append(row)
        for key in ("crossing", "compressed", "occluded"):
            label = f"{key}={bool(conditions.get(key, False))}"
            groups.setdefault(label, []).append(row)
    return {name: _aggregate(group) for name, group in sorted(groups.items())}


def evaluate_method(
    sample_paths: list[Path],
    prediction_path: Path,
    calibration_directory: Path | None = None,
    series_matching: str = "name",
) -> dict[str, Any]:
    predictions = _find_predictions(prediction_path)
    rows = []
    for expected_path in sample_paths:
        sample_id = expected_path.parent.name
        truth = _load_json(expected_path)
        if not isinstance(truth, dict):
            raise ValueError(f"{expected_path}: expected a JSON object")
        sample_id = truth.get("sample_id", sample_id)
        predicted = predictions.get(sample_id)
        if predicted is None:
            rows.append(
                {
                    "sample_id": sample_id,
                    "status": "missing_prediction",
                    "conditions": truth.get("conditions", {}),
                    "expected_series": len(truth.get("series", [])),
                    "predicted_series": 0,
                    "matched_series": 0,
                    "expected_points": sum(
                        len(s.get("points", [])) for s in truth.get("series", [])
                    ),
                    "predicted_points": 0,
                    "matched_points": 0,
                    "within_tolerance": 0,
                    "unrecovered_points": sum(
                        len(s.get("points", [])) for s in truth.get("series", [])
                    ),
                    "unmatched_predictions": 0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "mean_x_error": None,
                    "mean_y_error": None,
                    "normalized_y_mae": None,
                    "error": "prediction file not found",
                }
            )
            continue
        try:
            tolerances = None
            if calibration_directory is not None:
                calibration_path = calibration_directory / f"{sample_id}.json"
                tolerances = read_calibration_tolerances(calibration_path)
            rows.append(
                score_sample(
                    truth,
                    predicted,
                    sample_id,
                    tolerances,
                    series_matching,
                )
            )
        except (TypeError, ValueError, KeyError) as exc:
            rows.append(
                {
                    "sample_id": sample_id,
                    "status": "invalid_prediction",
                    "conditions": truth.get("conditions", {}),
                    "expected_points": sum(
                        len(s.get("points", [])) for s in truth.get("series", [])
                    ),
                    "predicted_points": 0,
                    "matched_points": 0,
                    "within_tolerance": 0,
                    "unrecovered_points": sum(
                        len(s.get("points", [])) for s in truth.get("series", [])
                    ),
                    "unmatched_predictions": 0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "mean_x_error": None,
                    "mean_y_error": None,
                    "normalized_y_mae": None,
                    "error": str(exc),
                }
            )
    rows.sort(key=lambda row: row["sample_id"])
    successful = [row for row in rows if row["status"] == "ok"]
    difficult = sorted(
        successful,
        key=lambda row: (
            row["f1"],
            -(row["normalized_y_mae"] or 0.0),
        ),
    )
    return {
        "summary": _aggregate(rows),
        "by_condition": _condition_groups(rows),
        "worst_cases": difficult[:10],
        "cases": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        type=Path,
        required=True,
        help="Dataset root or split folder containing expected.json files",
    )
    parser.add_argument(
        "--predictions",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Prediction folder or JSONL file; repeat for baselines and ablations",
    )
    parser.add_argument("--output", type=Path, default=Path("evaluation-report.json"))
    parser.add_argument(
        "--calibrations",
        type=Path,
        help="Per-sample axis tick anchors; applies the project 1%%/5%% tolerances",
    )
    parser.add_argument(
        "--series-matching",
        choices=("name", "geometry"),
        default="name",
        help="Match series by exact legend name (main scorer default) or trajectory geometry",
    )
    args = parser.parse_args()
    sample_paths = sorted(args.samples.rglob("expected.json"))
    if not sample_paths:
        parser.error("samples must contain at least one expected.json")
    methods: dict[str, Any] = {}
    try:
        for specification in args.predictions:
            if "=" not in specification:
                raise ValueError("predictions must use NAME=PATH")
            name, raw_path = specification.split("=", 1)
            if not name or name in methods:
                raise ValueError(f"invalid or duplicate method name: {name}")
            methods[name] = evaluate_method(
                sample_paths, Path(raw_path), args.calibrations, args.series_matching
            )
        report = {
            "schema_version": "1.0",
            "dataset_root": str(args.samples),
            "sample_count": len(sample_paths),
            "series_matching": args.series_matching,
            "tolerances": {
                "x_fraction_of_axis_span": X_TOLERANCE_FRACTION,
                "y_fraction_of_axis_span": Y_TOLERANCE_FRACTION,
                "source": "calibration tick anchors"
                if args.calibrations is not None
                else "ground-truth axis value range or point span",
            },
            "methods": methods,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
