"""Recheck the seven demo charts with the new CV and archived VLM predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .align import verify


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _assisted(sample, sample_id):
    """Recover original VLM order, without copying old CV pixels or decisions."""
    run = sample["runs"]["assisted"]
    report = run["report"]
    if run["vlm"]["state"] != "ok" or report["sample_id"] != sample_id:
        raise ValueError(f"{sample_id}: missing or mismatched assisted prediction")
    rows = report["aligned_points"] + report["disputed_points"]
    points = [row["vlm"] for row in rows if row["vlm"] is not None]
    if len(points) != report["summary"]["vlm_points"]:
        raise ValueError(f"{sample_id}: incomplete VLM archive")
    series = []
    for point in sorted(points, key=lambda p: (p["series_index"], p["point_index"])):
        i, j = point["series_index"], point["point_index"]
        if i == len(series):
            series.append({"name": point["name"], "points": []})
        if (i < 0 or i != len(series) - 1 or j != len(series[i]["points"])
                or point["name"] != series[i]["name"]):
            raise ValueError(f"{sample_id}: inconsistent VLM archive at ({i}, {j})")
        series[i]["points"].append({"x": point["x"], "y": point["y"]})
    return {
        "chart_type": "line", "sample_id": sample_id, "series": series,
        "x_axis": sample["axis"]["x_axis"], "y_axis": sample["axis"]["y_axis"],
    }


def verify_sample(sample_id, sample, cv, case):
    if (cv["sample_id"] != sample_id or cv["image_size"] != sample["size"]
            or cv["image_path"] != sample["image"]):
        raise ValueError(f"{sample_id}: CV does not match demo image")
    after = case["after"]
    if after["error"] or after["prediction"] is None:
        raise ValueError(f"{sample_id}: no automatic prediction")
    # Use the shared axis calibration only. Neither path needs point_details.
    tolerances = []
    for axis, fraction in (("x_axis", .01), ("y_axis", .05)):
        lo, hi = sample["axis"][axis]["range"]
        if hi <= lo:
            raise ValueError(f"{sample_id}: invalid {axis} range")
        tolerances.append((hi - lo) * fraction)

    reports = {}
    for mode, vlm in (("automatic", after["prediction"]), ("assisted", _assisted(sample, sample_id))):
        report = verify(cv, vlm, sample_id=sample_id, tolerances=tolerances)
        # The demo shows its empty state only for an empty series list.
        report["series"] = [s for s in report["series"] if s["points"]]
        report["vlm_mode"] = mode
        reports[mode] = report
    return reports


def demo_sample(sample, reports):
    """Keep the demo's image, calibration and credits, replace both old runs."""
    runs = {}
    for mode, report in reports.items():
        points = [row["vlm"] for row in report["aligned_points"] + report["disputed_points"]]
        missing = sum(1 for p in points if p and (p["x"] is None or p["y"] is None))
        source = "自动读图 staged" if mode == "automatic" else "人工辅助标定存档"
        reason = f"{source}，共 {report['summary']['vlm_points']} 个点。"
        if missing:
            reason += f"其中 {missing} 个点缺少坐标，保留在待复核记录中。"
        runs[mode] = {
            "cv": {"state": "ok", "reason": f"macOS Vision，提取 {report['summary']['cv_points']} 个点。"},
            "vlm": {"state": "partial" if missing else "ok", "reason": reason},
            "report": report,
        }
    return {**sample, "runs": runs}


def run(inputs, output, demo_output=None):
    demo = inputs / "app/hill_b/samples"
    cv_dir = inputs / "cv_engine/benchmarks/seven/predictions"
    vlm_dir = inputs / "vlm_engine/benchmarks/automatic-seven/cases"
    manifest = _read(demo / "index.json")
    ids = [item["id"] for item in manifest]
    if len(ids) != 7 or len(set(ids)) != 7 or any(not name.isidentifier() for name in ids):
        raise ValueError("expected seven distinct demo sample IDs")

    # Validate the entire input set before replacing any prior report.
    samples, results = {}, {}
    for sample_id in ids:
        filename = f"{sample_id}.json"
        samples[sample_id] = _read(demo / filename)
        results[sample_id] = verify_sample(
            sample_id, samples[sample_id], _read(cv_dir / filename), _read(vlm_dir / filename)
        )

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        path.write_text(text + "\n", encoding="utf-8")

    if demo_output is not None:
        demo_output.mkdir(parents=True, exist_ok=False)
        write(demo_output / "index.json", manifest)
        for sample_id, reports in results.items():
            write(demo_output / f"{sample_id}.json", demo_sample(samples[sample_id], reports))

    summary = {}
    for mode in ("automatic", "assisted"):
        counts, reasons, cases = Counter(), Counter(), {}
        for sample_id, reports in results.items():
            report = reports[mode]
            write(output / mode / f"{sample_id}.json", report)
            case = report["summary"]
            cases[sample_id] = case
            counts.update({k: case[k] for k in ("cv_points", "vlm_points", "aligned", "disputed")})
            reasons.update(case["by_reason"])
        summary[mode] = {"total": {**counts, "by_reason": dict(reasons)}, "cases": cases}
    write(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("."), help="Root of the three input trees")
    parser.add_argument("--output", type=Path, required=True, help="Destination for both modes")
    parser.add_argument("--demo-output", type=Path, help="New directory for the optional demo sample JSONs")
    args = parser.parse_args()
    try:
        summary = run(args.inputs, args.output, args.demo_output)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    for mode, data in summary.items():
        print(mode, json.dumps(data["total"]))


if __name__ == "__main__":
    main()
