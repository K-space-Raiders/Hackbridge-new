"""Compare chart predictions using tolerances derived from labeled axis spans."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
import math
from statistics import mean


COUNT_FIELDS = (
    "expected_points", "predicted_points", "matched_points", "within_tolerance",
    "unrecovered_points", "unmatched_predictions",
)


def read_tolerances(path):
    try:
        calibration = json.loads(path.read_text(encoding="utf-8"))
        tolerances = []
        for axis_name, fraction in (("x_axis", .01), ("y_axis", .05)):
            ticks = calibration[axis_name]["ticks"]
            if not isinstance(ticks, list) or any(
                not isinstance(tick, list) or len(tick) != 2 for tick in ticks
            ):
                raise ValueError(f"{axis_name}.ticks must be [pixel, value] pairs")
            values = [value for _, value in ticks]
            if len(values) < 2 or any(
                type(value) not in (int, float) or not math.isfinite(value) for value in values
            ):
                raise ValueError(f"{axis_name} needs at least two finite tick values")
            tolerance = (max(values) - min(values)) * fraction
            if not math.isfinite(tolerance) or tolerance <= 0:
                raise ValueError(f"{axis_name} needs a finite, nonzero span")
            tolerances.append(tolerance)
        return tuple(tolerances)
    except (KeyError, TypeError, OSError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: invalid scoring calibration: {exc}") from exc


def score_tolerant(actual, truth_points, tolerances, *, include_details=False):
    """Pair points on identically named curves by nearest x before scoring y."""
    x_tolerance, y_tolerance = tolerances
    truth = [(name, x, y) for (name, x), y in truth_points.items()]
    by_curve = defaultdict(list)
    for index, (name, x, _) in enumerate(truth):
        by_curve[name].append((x, index))
    sorted_curves = {}
    for name, coordinates in by_curve.items():
        coordinates.sort()
        sorted_curves[name] = ([x for x, _ in coordinates], coordinates)

    predictions = [
        (curve["name"], point["x"], point["y"])
        for curve in actual["series"] for point in curve["points"]
    ]
    candidates = []
    for prediction_index, (name, x, y) in enumerate(predictions):
        if x is None or y is None or name not in sorted_curves:
            continue
        xs, coordinates = sorted_curves[name]
        lo = bisect_left(xs, x - x_tolerance)
        hi = bisect_right(xs, x + x_tolerance)
        for truth_x, truth_index in coordinates[lo:hi]:
            x_error = abs(x - truth_x)
            if x_error <= x_tolerance:
                candidates.append((x_error, truth_index, prediction_index))

    matches, used_predictions = {}, set()
    errors = []
    for _, truth_index, prediction_index in sorted(candidates):
        if truth_index in matches or prediction_index in used_predictions:
            continue
        matches[truth_index] = prediction_index
        used_predictions.add(prediction_index)
        errors.append(abs(truth[truth_index][2] - predictions[prediction_index][2]))

    expected, predicted, matched = len(truth_points), len(predictions), len(errors)
    within = sum(error <= y_tolerance for error in errors)
    result = {
        "x_tolerance": x_tolerance,
        "y_tolerance": y_tolerance,
        "expected_points": expected,
        "predicted_points": predicted,
        "matched_points": matched,
        "within_tolerance": within,
        "unrecovered_points": expected - within,
        "unmatched_predictions": predicted - matched,
        "matched_y_mae": mean(errors) if errors else None,
    }

    if include_details:
        result["point_details"] = point_details(truth, predictions, matches, used_predictions, y_tolerance)
    return result


def point_details(truth, predictions, matches, used_predictions, y_tolerance):
    expected = []
    for index, (name, x, y) in enumerate(truth):
        row = {"series": name, "expected": {"x": x, "y": y}}
        if index in matches:
            _, predicted_x, predicted_y = predictions[matches[index]]
            delta_y = predicted_y - y
            row.update(
                status="within_tolerance" if abs(delta_y) <= y_tolerance else "outside_y_tolerance",
                predicted={"x": predicted_x, "y": predicted_y},
                delta={"x": predicted_x - x, "y": delta_y},
            )
        else:
            row["status"] = "missing"
        expected.append(row)
    unmatched = [
        {"series": name, "x": x, "y": y}
        for index, (name, x, y) in enumerate(predictions)
        if index not in used_predictions
    ]
    return {"expected": expected, "unmatched_predictions": unmatched}
