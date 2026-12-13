import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets.generate import _make_occlusions, _make_values, _split_counts
from evaluation.benchmark import (
    _align_points,
    _hungarian,
    main as benchmark_main,
    match_series,
    score_sample,
)


def chart(series, conditions=None):
    return {
        "chart_type": "line",
        "x_axis": {"name": "X", "unit": None, "scale": "linear"},
        "y_axis": {"name": "Y", "unit": None, "scale": "linear"},
        "conditions": conditions or {},
        "series": series,
    }


def curve(name, values, **extra):
    return {
        "name": name,
        **extra,
        "points": [
            {"x": x, "y": y, "x_px": x * 10, "y_px": (100 - y) * 2}
            for x, y in values
        ],
    }


class AssignmentTests(unittest.TestCase):
    def test_hungarian_finds_global_minimum(self):
        costs = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
        result = _hungarian(costs)
        self.assertEqual(sorted(result), [(0, 1), (1, 0), (2, 2)])
        self.assertEqual(sum(costs[i][j] for i, j in result), 5)

    def test_crossing_curves_keep_identity_when_prediction_order_is_reversed(self):
        truth = [
            curve("A", [(0, 10), (50, 90), (100, 10)]),
            curve("B", [(0, 90), (50, 10), (100, 90)]),
        ]
        prediction = [
            curve(None, [(0, 90), (50, 10), (100, 90)]),
            curve(None, [(0, 10), (50, 90), (100, 10)]),
        ]
        matches, missing, extra = match_series(truth, prediction)
        self.assertEqual([(i, j) for i, j, _ in matches], [(0, 1), (1, 0)])
        self.assertEqual(missing, [])
        self.assertEqual(extra, [])

    def test_point_alignment_skips_far_x_instead_of_forcing_a_bad_pair(self):
        truth = [(0, 1), (100, 1)]
        prediction = [(0, 1), (50, 1), (100, 1)]
        self.assertEqual(_align_points(truth, prediction, x_tolerance=1), [(0, 0), (1, 2)])

    def test_score_accepts_cv_point_aliases_and_measures_pixel_reprojection(self):
        truth = chart(
            [curve("A", [(0, 10), (100, 90)])],
            {"difficulty": "clean"},
        )
        prediction = chart(
            [
                {
                    "name": "A",
                    "points": [
                        {"x_val": 0, "y_val": 10, "x_px": 0, "y_px": 180},
                        {"x_val": 100, "y_val": 90, "x_px": 1000, "y_px": 20},
                    ],
                }
            ]
        )
        result = score_sample(truth, prediction, "sample-1")
        self.assertEqual(result["f1"], 1.0)
        self.assertEqual(result["mean_y_error"], 0)
        self.assertEqual(result["mean_pixel_reprojection_error_px"], 0)
        self.assertEqual(result["conditions"]["difficulty"], "clean")

    def test_empty_series_is_reported_missing_not_matched(self):
        truth = [curve("A", [(0, 0), (100, 100)])]
        prediction = [{"name": "A", "points": []}]
        matches, missing, extra = match_series(truth, prediction)
        self.assertEqual(matches, [])
        self.assertEqual(missing, [0])
        self.assertEqual(extra, [0])

    def test_dataset_split_counts_cover_all_samples(self):
        self.assertEqual(_split_counts(60), {"train": 42, "validation": 9, "test": 9})
        self.assertEqual(sum(_split_counts(7).values()), 7)

    def test_occlusion_boxes_stay_inside_plot_region(self):
        import random

        boxes = _make_occlusions(random.Random(7), (10, 20, 110, 120))
        self.assertTrue(boxes)
        for box in boxes:
            self.assertGreaterEqual(box["x0_px"], 10)
            self.assertLessEqual(box["x1_px"], 110)
            self.assertGreaterEqual(box["y0_px"], 20)
            self.assertGreater(box["y1_px"], box["y0_px"])
            self.assertLessEqual(box["y1_px"], 120)

    def test_crossing_generator_crosses_every_curve_pair(self):
        import random

        x_values, curves = _make_values(random.Random(11), 4, 9, crossing=True)
        self.assertEqual(len(x_values), 9)
        for left in range(len(curves)):
            for right in range(left + 1, len(curves)):
                differences = [
                    a - b for a, b in zip(curves[left], curves[right])
                ]
                self.assertTrue(
                    any(
                        differences[index] * differences[index + 1] <= 0
                        for index in range(len(differences) - 1)
                    ),
                    f"curves {left} and {right} should cross",
                )

    def test_cli_writes_multi_method_json_report_from_jsonl(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sample = root / "samples" / "test" / "sample-1"
            sample.mkdir(parents=True)
            truth = chart([curve("A", [(0, 10), (100, 90)])], {"difficulty": "clean"})
            truth["sample_id"] = "sample-1"
            (sample / "expected.json").write_text(json.dumps(truth), encoding="utf-8")
            prediction_path = root / "predictions.jsonl"
            prediction_path.write_text(json.dumps(truth) + "\n", encoding="utf-8")
            report_path = root / "report.json"
            arguments = [
                "benchmark",
                "--samples",
                str(root / "samples"),
                "--predictions",
                f"baseline={prediction_path}",
                "--output",
                str(report_path),
            ]
            with patch("sys.argv", arguments), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(benchmark_main(), 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["sample_count"], 1)
            self.assertEqual(report["methods"]["baseline"]["summary"]["f1"], 1.0)
            self.assertIn(
                "clean", report["methods"]["baseline"]["by_condition"]
            )


if __name__ == "__main__":
    unittest.main()
