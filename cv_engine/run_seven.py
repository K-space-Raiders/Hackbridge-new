"""Run CV on the seven-chart demo. Only the sample IDs and images are inputs."""

import argparse
import json
from pathlib import Path

from pipeline import extract_chart_data, render_reprojection_overlay

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path, help="app/hill_b directory with samples/index.json")
    parser.add_argument("out", type=Path)
    parser.add_argument("--ocr", default="auto")
    args = parser.parse_args()
    for folder in ("predictions", "overlays"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    samples = json.loads((args.demo / "samples/index.json").read_text(encoding="utf-8"))
    for sample in samples:
        key = sample["id"]
        image = "chart.png" if key == "hill_b" else f"samples/{key}.jpg"
        result = extract_chart_data(args.demo / image, markers=True, ocr_backend=args.ocr)
        result.update(sample_id=key, image_path=image)
        (args.out / "predictions" / f"{key}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        render_reprojection_overlay(args.demo / image, result, args.out / "overlays" / f"{key}.png")
        print(key, sum(len(s["points"]) for s in result["series"]), "points")
