"""Regressions for single-image alignment and dispute reporting."""

from copy import deepcopy
import json
import unittest

from vlm_engine.extract import parse_prediction
from verification import verify


def chart(*rows):
    return {
        "chart_type": "line",
        "x_axis": {"name": "Time", "unit": "s", "scale": "linear", "value_range": [0, 100]},
        "y_axis": {"name": "Rate", "unit": "%", "scale": "linear", "value_range": [0, 100]},
        "series": [
            {"name": name, "points": [{"x": x, "y": y} for x, y in points]}
            for name, points in rows
        ],
    }


class VerificationTests(unittest.TestCase):
    def test_reordered_series_tolerance_boundary_and_conflict(self):
        cv = chart(("A", [(5, 15), (0, 30)]), ("B", [(0, 10)]))
        vlm = chart(("B", [(0, 10)]), (" A ", [(1, 35), (5, 25)]))
        report = verify(cv, vlm)
        self.assertEqual(report["summary"]["aligned"], 2)
        self.assertEqual(report["summary"]["by_reason"], {"y_conflict": 1})
        self.assertEqual(report["disputed_points"][0]["delta"], {"x": 0, "y": 10})
        public = parse_prediction(json.dumps(report))
        self.assertEqual(public["series"][0]["points"], [{"x": 0, "y": 30}])

    def test_ocr_fragments_compete_for_one_vlm_series(self):
        # On hill_b the CV backend detected a subset of the red curve a second time.
        red = [(0, 0), (10, 20), (20, 35), (30, 55)]
        cv = chart(("ooe", red[:3]), ("Iw", red))
        vlm = chart(("WT", [(0, 0), (10, 4), (20, 9)]), ("Gfap Smo CKO", red))
        report = verify(cv, vlm)
        self.assertEqual(report["summary"]["aligned"], 4)
        self.assertEqual(report["series"][0]["match"], "trajectory")
        self.assertEqual(report["series"][0]["cv_index"], 1)
        self.assertEqual(report["summary"]["by_reason"], {
            "series_ambiguous": 3, "series_unmatched": 3,
        })
        cv["series"][0]["points"] = cv["series"][1]["points"]
        self.assertEqual(verify(cv, vlm)["summary"]["aligned"], 0)

    def test_nulls_duplicates_and_unpaired_points_are_accounted_for_once(self):
        cv = chart(("A", [(1, 2), (1, 3), (3, None), (8, 7)]))
        vlm = chart(("A", [(1, 2), (3, 4), (None, 6), (20, 6)]))
        report = verify(cv, vlm)
        self.assertEqual(report["summary"]["aligned"], 0)
        self.assertEqual(report["summary"]["by_reason"], {
            "ambiguous_x": 3, "missing_coordinate": 2, "cv_only": 1, "vlm_only": 1,
        })
        for side in ("cv", "vlm"):
            indices = [row[side]["point_index"] for row in report["disputed_points"] if row[side]]
            self.assertEqual(sorted(indices), [0, 1, 2, 3])

    def test_aliases_projection_and_calibration_override(self):
        cv = chart(("A", []))
        cv["series"][0]["points"] = [{"x_val": 1, "y_val": 20, "x_px": 4.5, "y_px": 40}]
        cv["axes"] = {
            "x": {"mapping": {"slope": 0.2, "intercept": 0}, "ticks": [{"value": 0}, {"value": 10}]},
            "y": {"mapping": {"slope": -2, "intercept": 100}},
        }
        vlm = chart(("A", [(1.5, 22)]))
        original = deepcopy(vlm)
        self.assertEqual(verify(cv, vlm)["summary"]["aligned"], 0)
        row = verify(cv, vlm, tolerances=(0.5, 2))["aligned_points"][0]
        self.assertEqual(row["cv"]["x_px"], 4.5)
        self.assertEqual((row["vlm"]["x_px"], row["vlm"]["y_px"]), (7.5, 39))
        self.assertEqual(vlm, original)

    def test_ocr_superscripts_and_case_sensitive_units(self):
        cv = chart(("A", [(0, 2)]))
        vlm = deepcopy(cv)
        cv["y_axis"]["unit"], vlm["y_axis"]["unit"] = "mm3", "mm³"
        report = verify(cv, vlm)
        self.assertEqual(report["summary"]["aligned"], 1)
        self.assertEqual(report["warnings"], [
            {"axis": "y_axis", "cv_unit": "mm3", "vlm_unit": "mm³"},
        ])
        cv["y_axis"]["unit"], vlm["y_axis"]["unit"] = "mV", "MV"
        self.assertEqual(verify(cv, vlm)["summary"]["by_reason"], {"unit_mismatch": 2})

    def test_conflicting_units_and_unusable_mapping_block_alignment(self):
        cv = chart(("A", [(0, 2)]))
        vlm = deepcopy(cv)
        vlm["x_axis"]["unit"] = "ms"
        self.assertEqual(verify(cv, vlm)["summary"]["by_reason"], {"unit_mismatch": 2})
        cv["axes"] = {"x": {"mapping": {"slope": 0, "intercept": 1}}}
        self.assertEqual(verify(cv, cv)["summary"]["by_reason"], {"invalid_mapping": 2})

    def test_mismatched_images_and_invalid_data(self):
        for field, a, b in (
            ("sample_id", "lim_b", "lim_d"),
            ("image_size", {"width": 10, "height": 10}, {"width": 12, "height": 10}),
        ):
            with self.assertRaisesRegex(ValueError, field):
                verify(dict(chart(), **{field: a}), dict(chart(), **{field: b}))
        for invalid in (True, "2.1", float("nan")):
            with self.assertRaises(ValueError):
                verify(chart(("A", [(1, invalid)])), chart())


if __name__ == "__main__":
    unittest.main()
