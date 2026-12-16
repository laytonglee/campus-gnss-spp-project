import sys
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import create_analysis_figures


class AnalysisPlotTests(unittest.TestCase):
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
