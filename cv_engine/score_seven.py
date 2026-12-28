"""Evaluate saved predictions separately from extraction on the seven demo images."""

import argparse
import json
from pathlib import Path

from vlm_engine.scoring import score_tolerant

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    scores = {}
    for sample in json.loads((args.demo / "samples/index.json").read_text()):
        key = sample["id"]
        reference = json.loads((args.benchmark / "cases" / f"{key}.json").read_text())
        expected = reference["after"]["point_details"]["expected"]
        truth = {(t["series"], t["expected"]["x"]): t["expected"]["y"] for t in expected}
        demo = json.loads((args.demo / "samples" / f"{key}.json").read_text())
        limits = demo["runs"]["assisted"]["report"]["tolerances"]
        cv = json.loads((args.results / "predictions" / f"{key}.json").read_text())
        score = score_tolerant(cv, truth, (limits["x"], limits["y"]), include_details=True)
        scores[key] = score
        print(key, score["within_tolerance"], "/", len(truth), "unmatched", score["unmatched_predictions"])
    (args.results / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
