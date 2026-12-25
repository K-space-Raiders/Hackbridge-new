"""Batch input and demo handoff regressions, independent of the PR snapshots."""

from copy import deepcopy
import unittest

from verification import verify
from verification.run_seven import demo_sample, verify_sample
from verification.test_align import chart


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.cv = chart(("A", [(1, 10), (4, 20)]))
        self.cv.update(sample_id="test", image_path="test.png", image_size={"width": 120, "height": 100})
        self.cv["axes"] = {"x": {"mapping": {"slope": 0.5, "intercept": 0}}}
        old_cv = chart(("A", [(4, 20)]))
        old_cv["axes"] = {"x": {"mapping": {"slope": 1, "intercept": 0}}}
        old = verify(old_cv, self.cv, tolerances=(1, 5))
        self.sample = {
            "size": self.cv["image_size"], "image": "test.png",
            "axis": {k: dict(self.cv[k], range=[0, 100]) for k in ("x_axis", "y_axis")},
            "runs": {"assisted": {"vlm": {"state": "ok"}, "report": old}},
        }
        self.case = {"after": {"prediction": chart(("A", [(1, None), (4, 60)])), "error": None}}

    def check_sample(self):
        return verify_sample("test", self.sample, self.cv, self.case)

    def test_prediction_only_and_demo_empty_state(self):
        reports = self.check_sample()
        self.case["before"] = {"prediction": self.cv}
        self.case["after"]["point_details"] = {"expected": [{"unexpected": 42}]}
        self.assertEqual(self.check_sample(), reports)
        auto = reports["automatic"]
        self.assertEqual(auto["series"], [])
        self.assertEqual(auto["summary"]["by_reason"], {"missing_coordinate": 1, "y_conflict": 1})
        demo = demo_sample(self.sample, reports)
        self.assertEqual(demo["runs"]["automatic"]["vlm"]["state"], "partial")
        self.assertEqual(demo["runs"]["assisted"]["report"]["summary"]["aligned"], 2)
        self.assertEqual(self.sample["runs"]["assisted"]["report"]["summary"]["aligned"], 1)

    def test_assisted_reorders_points_and_reprojects_with_new_mapping(self):
        rows = self.check_sample()["assisted"]["aligned_points"]
        self.assertEqual([(r["vlm"]["point_index"], r["vlm"]["x_px"]) for r in rows], [(0, 2), (1, 8)])

    def test_reject_wrong_sample_and_corrupt_archives(self):
        cv = deepcopy(self.cv)
        cv["sample_id"] = "other"
        with self.assertRaisesRegex(ValueError, "CV does not match"):
            verify_sample("test", self.sample, cv, self.case)
        self.case["after"]["error"] = "failed"
        with self.assertRaisesRegex(ValueError, "automatic"):
            self.check_sample()
        self.case["after"]["error"] = None
        archive = self.sample["runs"]["assisted"]["report"]
        archive["aligned_points"][0]["vlm"]["point_index"] = 0
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.check_sample()
        archive["disputed_points"].clear()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.check_sample()
