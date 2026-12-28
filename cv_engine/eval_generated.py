"""Score every image in a fresh datasets.generate manifest, including failures."""

import argparse
import json
from pathlib import Path

from pipeline import extract_chart_data
from vlm_engine.scoring import score_tolerant

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ocr", default="tesseract")
    args = parser.parse_args()
    reports = []
    for line in (args.dataset / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        error = None
        try:
            chart = extract_chart_data(args.dataset / row["image_path"], ocr_backend=args.ocr, markers=True)
        except ValueError as exc:
            error = str(exc)
            chart = {"series": []}
        label = json.loads((args.dataset / row["label_path"]).read_text())
        truth = {(s["name"], p["x"]): p["y"] for s in label["series"] for p in s["points"]}
        limits = []
        for axis, ratio in [("x_axis", 0.01), ("y_axis", 0.05)]:
            low, high = label[axis]["value_range"]
            limits.append((high - low) * ratio)
        score = score_tolerant(chart, truth, limits)
        reports.append(
            dict(sample=row["sample_id"], condition=row["conditions"]["difficulty"], error=error, **score)
        )
    args.output.write_text(json.dumps(reports, indent=2) + "\n")
    for key in ("expected_points", "within_tolerance", "unmatched_predictions"):
        print(key, sum(row[key] for row in reports))
