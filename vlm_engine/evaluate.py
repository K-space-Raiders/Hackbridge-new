"""Run or score chart predictions against a directory of labeled samples."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

from .extract import DEFAULT_MODEL, PROMPT_STYLES, load_predictor, parse_prediction
from .scoring import COUNT_FIELDS, read_tolerances, score_tolerant


def group_points(chart):
    grouped = defaultdict(list)
    for series in chart["series"]:
        for point in series["points"]:
            grouped[(series["name"], point["x"])].append(point["y"])
    return grouped


def read_truth(path):
    chart = parse_prediction(path.read_text(encoding="utf-8"))
    names = [series["name"] for series in chart["series"]]
    points = group_points(chart)
    if not points or None in names or len(names) != len(set(names)):
        raise ValueError(f"{path}: truth needs points and distinct curve names")
    for (_, x), ys in points.items():
        if x is None or len(ys) != 1 or ys[0] is None:
            raise ValueError(f"{path}: truth requires unique x and numeric x/y per curve")
    return chart, {key: values[0] for key, values in points.items()}


def score(actual, expected, truth_points):
    predictions = group_points(actual)
    predicted_names = {series["name"] for series in actual["series"]}
    expected_names = {series["name"] for series in expected["series"]}
    axis_matches = {axis: actual[axis] == expected[axis] for axis in ("x_axis", "y_axis")}
    stats = {
        "expected_points": len(truth_points),
        "predicted_points": sum(map(len, predictions.values())),
        "missing_points": 0,
        "ambiguous_points": 0,
        "unreadable_y_points": 0,
        "axis_matches": axis_matches,
        "missing_series": sorted(expected_names - predicted_names),
        "unexpected_series": sorted(predicted_names - expected_names, key=str),
    }
    errors = []
    for key, expected_y in truth_points.items():
        ys = predictions.get(key, [])
        if not ys:
            stats["missing_points"] += 1
        elif len(ys) > 1:
            stats["ambiguous_points"] += 1
        elif ys[0] is None:
            stats["unreadable_y_points"] += 1
        else:
            errors.append(abs(ys[0] - expected_y))
    stats["extra_points"] = sum(
        len(ys) - int(key in truth_points) for key, ys in predictions.items()
    )
    stats["matched_points"] = len(errors)
    stats["exact_points"] = errors.count(0)
    stats["matched_y_mae"] = mean(errors) if errors else None
    return stats


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="Directory of case folders")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model ID or local directory")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--prompt-style", choices=PROMPT_STYLES, default="baseline")
    parser.add_argument("--min-image-side", type=int, default=0, help="Upscale small images to this short side")
    parser.add_argument("--calibrations", type=Path, help="Directory of per-image <case>.json calibrations")
    parser.add_argument("--predictions", type=Path, help="Score existing <case>.json files")
    parser.add_argument(
        "--scoring-calibrations", type=Path,
        help="Also score with x/y tolerances of 1%%/5%% of each case's labeled axis spans",
    )
    parser.add_argument(
        "--point-details", action="store_true", help="Include point-level tolerance diagnostics",
    )
    args = parser.parse_args()
    if args.point_details and args.scoring_calibrations is None:
        parser.error("--point-details requires --scoring-calibrations")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.min_image_side < 0:
        parser.error("--min-image-side must be nonnegative")
    if args.calibrations is not None and (args.predictions is not None or args.min_image_side):
        parser.error("--calibrations requires inference at the original image size")
    cases = sorted(args.samples.glob("*/expected.json"))
    if not cases:
        parser.error("samples must contain at least one <case>/expected.json")
    if args.output.exists():
        parser.error("output directory must be new")
    if args.predictions is not None and not args.predictions.is_dir():
        parser.error("predictions must be a directory")

    try:
        labeled = [(path.parent, *read_truth(path)) for path in cases]
        tolerances = {}
        if args.scoring_calibrations is not None:
            tolerances = {
                folder.name: read_tolerances(args.scoring_calibrations / f"{folder.name}.json")
                for folder, _, _ in labeled
            }
        predict = None
        if args.predictions is None:
            predict = load_predictor(
                args.model, args.max_tokens, args.min_image_side, args.prompt_style
            )
        args.output.mkdir(parents=True)
        predictions_dir = args.output / "predictions"
        predictions_dir.mkdir()
        raw_dir = args.output / "raw"
        if predict is not None:
            raw_dir.mkdir()
        results = []
        for folder, expected, truth_points in labeled:
            row = {"case": folder.name}
            try:
                if predict is None:
                    raw = (args.predictions / f"{folder.name}.json").read_text(encoding="utf-8")
                else:
                    chart = folder / "chart.png"
                    if not chart.is_file():
                        raise ValueError(f"missing image {chart}")
                    calibration = None
                    if args.calibrations is not None:
                        path = args.calibrations / f"{folder.name}.json"
                        calibration = json.loads(path.read_text(encoding="utf-8"))
                        if not isinstance(calibration, dict):
                            raise ValueError("calibration must be a JSON object")
                    raw = predict(chart, calibration)
                    (raw_dir / f"{folder.name}.txt").write_text(raw, encoding="utf-8")
                actual = parse_prediction(raw)
                row.update(status="ok", **score(actual, expected, truth_points))
                write_json(predictions_dir / f"{folder.name}.json", actual)
            except (OSError, RuntimeError, ValueError) as exc:
                row = {"case": folder.name, "status": "error", "error": str(exc)}
            if folder.name in tolerances:
                scored_chart = actual if row["status"] == "ok" else {"series": []}
                row["tolerance_score"] = score_tolerant(
                    scored_chart, truth_points, tolerances[folder.name],
                    include_details=args.point_details,
                )
            results.append(row)

        passed = [row for row in results if row["status"] == "ok"]
        point_metrics = (
            "expected_points", "predicted_points", "matched_points", "exact_points",
            "missing_points", "extra_points", "ambiguous_points", "unreadable_y_points",
        )
        report = {
            "model": args.model if predict is not None else None,
            "max_tokens": args.max_tokens if predict is not None else None,
            "min_image_side": args.min_image_side if predict is not None else None,
            "calibrated": args.calibrations is not None,
            "prompt_style": args.prompt_style if predict is not None and args.calibrations is None else None,
            "cases": results,
            "scored_cases": len(passed),
            "failed_cases": len(results) - len(passed),
            "scored_case_totals": {
                metric: sum(row[metric] for row in passed) for metric in point_metrics
            },
        }
        if tolerances:
            report["tolerance_totals"] = {
                metric: sum(row["tolerance_score"][metric] for row in results)
                for metric in COUNT_FIELDS
            }
        write_json(args.output / "report.json", report)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    return int(len(passed) != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
