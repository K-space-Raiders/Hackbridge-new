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
    read_calibration_tolerances,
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
        matches, missing, extra = match_series(
            truth, prediction, strategy="geometry"
        )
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

    def test_empty_cv_axis_text_is_normalized_to_json_null(self):
        from evaluation.benchmark import normalize_chart

        prediction = chart(
            [
                {
                    "name": "",
                    "legend_label": "Recovered legend",
                    "points": [{"x_val": 1, "y_val": 2}],
                }
            ]
        )
        prediction["x_axis"]["name"] = ""
        prediction["y_axis"]["unit"] = "  "

        normalized = normalize_chart(prediction, "sample-1")

        self.assertIsNone(normalized["x_axis"]["name"])
        self.assertIsNone(normalized["y_axis"]["unit"])
        self.assertEqual(normalized["series"][0]["name"], "Recovered legend")

    def test_default_matching_requires_exact_series_names(self):
        truth = [curve("Expected label", [(0, 10), (100, 90)])]
        prediction = [curve("OCR typo", [(0, 10), (100, 90)])]

        matches, missing, extra = match_series(truth, prediction)

        self.assertEqual(matches, [])
        self.assertEqual(missing, [0])
        self.assertEqual(extra, [0])
        self.assertEqual(
            len(match_series(truth, prediction, strategy="geometry")[0]), 1
        )

    def test_null_valued_outputs_count_as_unmatched_predictions(self):
        truth = chart([curve("A", [(0, 10), (100, 90)])])
        prediction = chart(
            [
                {
                    "name": "A",
                    "points": [
                        {"x": 0, "y": 10},
                        {"x": 100, "y": None},
                    ],
                }
            ]
        )

        result = score_sample(truth, prediction, "sample-1")

        self.assertEqual(result["predicted_points"], 2)
        self.assertEqual(result["matched_points"], 1)
        self.assertEqual(result["within_tolerance"], 1)
        self.assertEqual(result["unrecovered_points"], 1)
        self.assertEqual(result["unmatched_predictions"], 1)

    def test_calibration_tolerances_use_labeled_tick_spans(self):
        with tempfile.TemporaryDirectory() as temporary:
            calibration_path = Path(temporary) / "sample-1.json"
            calibration_path.write_text(
                json.dumps(
                    {
                        "x_axis": {"ticks": [[10, 0], [210, 100]]},
                        "y_axis": {"ticks": [[210, 0], [10, 200]]},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                read_calibration_tolerances(calibration_path), (1.0, 10.0)
            )

    def test_empty_series_is_reported_missing_not_matched(self):
        truth = [curve("A", [(0, 0), (100, 100)])]
        prediction = [{"name": "A", "points": []}]
        matches, missing, extra = match_series(
            truth, prediction, strategy="geometry"
        )
        self.assertEqual(matches, [])
        self.assertEqual(missing, [0])
        self.assertEqual(extra, [0])

    def test_exact_name_matches_series_even_when_it_has_no_numeric_points(self):
        truth = [curve("A", [(0, 0), (100, 100)])]
        prediction = [{"name": "A", "points": []}]

        matches, missing, extra = match_series(truth, prediction)

        self.assertEqual([(i, j) for i, j, _ in matches], [(0, 0)])
        self.assertEqual(missing, [])
        self.assertEqual(extra, [])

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
            calibration_dir = root / "calibrations"
            calibration_dir.mkdir()
            (calibration_dir / "sample-1.json").write_text(
                json.dumps(
                    {
                        "x_axis": {"ticks": [[0, 0], [100, 100]]},
                        "y_axis": {"ticks": [[100, 0], [0, 100]]},
                    }
                ),
                encoding="utf-8",
            )
            prediction_path = root / "predictions.jsonl"
            prediction_path.write_text(json.dumps(truth) + "\n", encoding="utf-8")
            report_path = root / "report.json"
            arguments = [
                "benchmark",
                "--samples",
                str(root / "samples"),
                "--calibrations",
                str(calibration_dir),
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
