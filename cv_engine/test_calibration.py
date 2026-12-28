import unittest

import numpy as np

from axis_calibrator import _robust_linear_fit, calibrate_axes, detect_plot_area, parse_numeric
from ocr_engine import OCRBox


class CalibrationTests(unittest.TestCase):
    def test_tick_suffix(self):
        self.assertEqual(parse_numeric("−0.5•"), -0.5)
        self.assertEqual(parse_numeric("0.0+"), 0)
        self.assertIsNone(parse_numeric("day 0"))

    def test_open_frame_and_joined_labels(self):
        image = np.full((200, 300, 3), 255, np.uint8)
        image[22:151, 60] = 0
        image[150, 60:201] = 0
        image[163:176, 96:105] = 0
        image[163:176, 150:168] = 0
        plot = detect_plot_area(image)
        self.assertEqual((plot.x_min, plot.y_min, plot.x_max, plot.y_max), (60, 22, 200, 150))
        boxes = [OCRBox("910", 94, 161, 171, 178), OCRBox("1", 38, 16, 50, 28), OCRBox("0", 38, 144, 50, 156)]
        x, y, _ = calibrate_axes(image, plot, boxes)
        self.assertEqual([t.value for t in x.ticks], [9, 10])
        self.assertAlmostEqual(y.px_to_val(86), 0.5)

    def test_merged_number_does_not_inflate_tolerance(self):
        x = np.array([10, 30, 50, 70, 90])
        _, _, _, keep = _robust_linear_fit(x, np.array([5, 6, 7, 8, 910]))
        self.assertEqual(keep.tolist(), [True, True, True, True, False])

    def test_flat_axis_is_invalid(self):
        with self.assertRaises(ValueError):
            _robust_linear_fit(np.array([10, 50]), np.array([1, 1]))

    def test_open_swatch_prefix_and_numeric_label(self):
        from marker_detector import detect_markers
        from axis_calibrator import PlotArea

        image = np.full((160, 240, 3), 255, np.uint8)
        image[24:35, 140:151] = 0
        image[26:33, 142:149] = 255
        image[54:65, 140:151] = 0
        image[54:65, 173:179] = 0
        boxes = [OCRBox("-6- Control", 135, 20, 220, 39), OCRBox("6-week group", 135, 50, 225, 69)]
        legends, _ = detect_markers(image, PlotArea(10, 20, 120, 150), None, None, boxes)
        self.assertEqual([legend.label for legend in legends], ["Control", "6-week group"])
