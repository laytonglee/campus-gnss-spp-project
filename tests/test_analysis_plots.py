import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import create_analysis_figures, run_analysis
from rinex_reader import parse_nav, parse_obs


class AnalysisPlotTests(unittest.TestCase):
    def test_analysis_writes_dop_for_fixes_and_not_rejected_epochs(self):
        data = Path(__file__).resolve().parents[1] / "data"
        approximate, indices, epochs = parse_obs(data / "trajectory_data_from_studyroom_to_dorm.obs")
        nav = parse_nav(data / "trajectory_data_from_studyroom_to_dorm.nav")
        rejected = dict(epochs[1], measurements={})
        with tempfile.TemporaryDirectory() as directory, \
             patch("analysis.parse_obs", return_value=(approximate, indices, [epochs[0], rejected])), \
             patch("analysis.parse_nav", return_value=nav):
            output = Path(directory)
            run_analysis(data / "test.obs", data / "test.nav", output)
            with (output / "spp_results.csv").open(newline="") as stream:
                first, second = list(csv.DictReader(stream))
            self.assertEqual(first["fixed"], "1")
            self.assertAlmostEqual(float(first["hdop"])**2 + float(first["vdop"])**2,
                                   float(first["pdop"])**2, places=9)
            self.assertEqual(second["fixed"], "0")
            self.assertTrue(math.isnan(float(second["hdop"])))
            self.assertTrue(math.isnan(float(second["vdop"])))
            with (output / "position_statistics.csv").open(newline="") as stream:
                metrics = {row["metric"]: row["value"] for row in csv.DictReader(stream)}
            self.assertAlmostEqual(float(metrics["median_hdop"]), float(first["hdop"]))
            self.assertAlmostEqual(float(metrics["median_vdop"]), float(first["vdop"]))

    def test_irregular_elapsed_times_and_missing_fix_are_preserved(self):
        elapsed = np.array([0.0, 0.5, 2.0])
        enu = np.array([[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan], [4.0, 5.0, 6.0]])
        pdop = np.array([2.0, np.nan, 3.0])
        residuals = np.array([10.0, np.nan, 20.0])
        figures = create_analysis_figures(elapsed, enu, pdop, residuals)
        try:
            self.assertEqual(set(figures), {
                "trajectory_analysis.png", "trajectory.png", "enu_vs_time.png",
                "pdop.png", "residuals.png",
            })
            trajectory = figures["trajectory.png"].axes[0].lines[0]
            np.testing.assert_equal(trajectory.get_xdata(), enu[:, 0])
            np.testing.assert_equal(trajectory.get_ydata(), enu[:, 1])
            for index, axis in enumerate(figures["enu_vs_time.png"].axes):
                np.testing.assert_equal(axis.lines[0].get_xdata(), elapsed)
                np.testing.assert_equal(axis.lines[0].get_ydata(), enu[:, index])
            for filename, values in (("pdop.png", pdop), ("residuals.png", residuals)):
                line = figures[filename].axes[0].lines[0]
                np.testing.assert_equal(line.get_xdata(), elapsed)
                np.testing.assert_equal(line.get_ydata(), values)
        finally:
            for figure in figures.values():
                plt.close(figure)


if __name__ == "__main__":
    unittest.main()
