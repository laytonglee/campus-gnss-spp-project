import math
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atmosphere import azimuth_elevation, geodetic, klobuchar, saastamoinen
from constants import C, OMEGA_E
from experimental_solver import Experiment, solve_experiment
from run_experiments import configurations, read_reference, reference_enu, reference_error_statistics, run
from rinex_reader import parse_nav, parse_obs


class AtmosphericModelTests(unittest.TestCase):
    def test_geodetic_and_local_angles_on_equator(self):
        receiver = np.array([6378137.0, 0.0, 0.0])
        latitude, longitude, height = geodetic(receiver)
        np.testing.assert_allclose([latitude, longitude, height], [0, 0, 0], atol=1e-8)
        azimuth, elevation = azimuth_elevation(receiver, receiver + [1, 1, 0])
        self.assertAlmostEqual(azimuth, math.pi / 2)
        self.assertAlmostEqual(elevation, math.pi / 4)

    def test_klobuchar_zero_coefficients_and_noon_amplitude(self):
        alpha = (1e-8, 0, 0, 0)
        beta = (72000, 0, 0, 0)
        factor = 1 + 16 * (0.53 - 0.5) ** 3
        self.assertAlmostEqual(klobuchar(0, 0, 0, 0, math.pi / 2, alpha, beta), C * factor * 5e-9)
        self.assertAlmostEqual(klobuchar(50400, 0, 0, 0, math.pi / 2, alpha, beta),
                               C * factor * 15e-9)
        with self.assertRaises(ValueError):
            klobuchar(0, 0, 0, 0, 0, (0,), beta)

    def test_troposphere_dry_zenith_and_floor(self):
        zenith = saastamoinen(0, 0, math.pi / 2, 1013.25, 293.15, 0)
        self.assertAlmostEqual(zenith, 0.0022768 * 1013.25 / (1 - 0.00266))
        low = saastamoinen(0, 0, 0, 1013.25, 293.15, 0)
        self.assertAlmostEqual(low, zenith / math.sin(math.radians(5)))
        with self.assertRaises(ValueError):
            saastamoinen(0, 0, 0, 1013.25, 293.15, 2)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.receiver = np.array([6378137.0, 0, 0])
        self.satellites = []
        for index, (azimuth, elevation) in enumerate(
            [(0, 70), (60, 35), (120, 25), (180, 50), (240, 15), (300, 8)]
        ):
            a, e = math.radians(azimuth), math.radians(elevation)
            direction = np.array([math.sin(e), math.cos(e) * math.sin(a), math.cos(e) * math.cos(a)])
            position = self.receiver + 22000000 * direction
            sagnac = OMEGA_E / C * (position[0] * self.receiver[1] - position[1] * self.receiver[0])
            pseudorange = 22000000 + sagnac + 1000 + [0, 1, -2, 1, 0, 30][index]
            self.satellites.append((f"G{index + 1:02d}", position, 0.0, pseudorange))

    def solve(self, config):
        with patch("experimental_solver.prepare_satellite_measurements", return_value=self.satellites):
            return solve_experiment(0, {}, {}, np.r_[self.receiver, 0.0], config)

    def test_elevation_mask_and_weighted_solution(self):
        ordinary, _, _, _, _ = self.solve(Experiment("ordinary"))
        weighted, _, details, _, _ = self.solve(Experiment("weighted", weighting="elevation"))
        self.assertIsNotNone(ordinary)
        self.assertIsNotNone(weighted)
        self.assertGreater(np.linalg.norm(ordinary - weighted), 0.01)
        self.assertLess(details[-1]["weight"], details[0]["weight"])
        _, _, masked, _, _ = self.solve(Experiment("masked", mask_deg=10))
        self.assertEqual(len(masked), 5)
        self.assertNotIn("G06", [item["prn"] for item in masked])

    def test_insufficient_satellites_and_no_redundant_outlier_claim(self):
        _, _, _, count, reason = self.solve(Experiment("masked", mask_deg=40))
        self.assertEqual(count, 2)
        self.assertEqual(reason, "insufficient_satellites")
        _, _, details, _, excluded = self.solve(Experiment("outliers", outliers=True))
        self.assertEqual(excluded, "")
        self.assertEqual(len(details), 6)

    def test_outlier_removed_when_sufficient_redundancy(self):
        satellites = []
        for index in range(24):
            azimuth = index * 2 * math.pi / 24
            elevation = math.radians(15 + (index * 23) % 70)
            direction = np.array([math.sin(elevation), math.cos(elevation) * math.sin(azimuth),
                                  math.cos(elevation) * math.cos(azimuth)])
            position = self.receiver + 22000000 * direction
            sagnac = OMEGA_E / C * (position[0] * self.receiver[1] - position[1] * self.receiver[0])
            pseudorange = 22000000 + sagnac + 1000 + (100 if index == 0 else 0)
            satellites.append((f"G{index + 1:02d}", position, 0.0, pseudorange))
        with patch("experimental_solver.prepare_satellite_measurements", return_value=satellites):
            state, _, _, count, excluded = solve_experiment(
                0, {}, {}, np.r_[self.receiver, 0.0], Experiment("outliers", outliers=True)
            )
        self.assertEqual(excluded, "G01")
        self.assertEqual(count, 23)
        np.testing.assert_allclose(state[:3], self.receiver, atol=1e-3)

    def test_reference_exact_coordinates_and_coefficient_validation(self):
        reference = np.array([6378137.0, 0, 0])
        np.testing.assert_allclose(reference_enu(reference + [3, 1, 2], reference), [1, 2, 3])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.csv"
            path.write_text("time_gps_seconds,x_m,y_m,z_m\n1,6378137,0,0\n")
            self.assertEqual(set(read_reference(path)), {1.0})
            path.write_text("time_gps_seconds,x_m,y_m,z_m\n1,6378137,0,0\n1,6378137,0,0\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_reference(path)
        with self.assertRaises(ValueError):
            configurations({"alpha": [0], "beta": [0]})
        with self.assertRaises(ValueError):
            Experiment("iono", ionosphere=True)

    def test_reference_error_statistics_and_missing_reference(self):
        stats = reference_error_statistics(np.array([[3., 4., 0.], [1., 0., 2.]]))
        self.assertEqual(stats["east_mean_error_m"], 2.0)
        self.assertEqual(stats["north_mean_error_m"], 2.0)
        self.assertEqual(stats["up_mean_error_m"], 1.0)
        self.assertAlmostEqual(stats["east_error_std_m"], math.sqrt(2))
        self.assertAlmostEqual(stats["north_error_std_m"], math.sqrt(8))
        self.assertAlmostEqual(stats["horizontal_mean_error_m"], 3.0)
        self.assertAlmostEqual(stats["3d_rmse_m"], math.sqrt(15))
        self.assertTrue(math.isnan(reference_error_statistics(np.zeros((0, 3)))["east_mean_error_m"]))
        self.assertTrue(math.isnan(reference_error_statistics(np.zeros((1, 3)))["east_error_std_m"]))
        with self.assertRaises(ValueError):
            reference_error_statistics(np.array([[math.nan, 0, 0]]))

    def test_runner_writes_reference_and_coefficient_configurations(self):
        data = Path(__file__).resolve().parents[1] / "data"
        approximate, indices, epochs = parse_obs(data / "trajectory_data_from_studyroom_to_dorm.obs")
        nav = parse_nav(data / "trajectory_data_from_studyroom_to_dorm.nav")
        with tempfile.TemporaryDirectory() as directory, \
             patch("run_experiments.parse_obs", return_value=(approximate, indices, epochs[:1])), \
             patch("run_experiments.parse_nav", return_value=nav):
            output = Path(directory)
            with self.assertRaisesRegex(ValueError, "no timestamps matching"):
                run(data / "test.obs", data / "test.nav", output, None,
                    {epochs[0]["time"] + 1: approximate}, "synthetic test")
            run(data / "test.obs", data / "test.nav", output,
                {"alpha": [0, 0, 0, 0], "beta": [0, 0, 0, 0]},
                {epochs[0]["time"]: approximate}, "synthetic test")
            with (output / "comparison.csv").open(newline="") as stream:
                summaries = {row["config"]: row for row in csv.DictReader(stream)}
            self.assertEqual(summaries["baseline"]["reference_matches"], "1")
            self.assertIn("combined", summaries)
            self.assertTrue(math.isfinite(float(summaries["ionosphere"]["3d_rmse_m"])))
            for name in ("baseline", "wls_10"):
                self.assertTrue(math.isfinite(float(summaries[name]["median_hdop"])))
                self.assertTrue(math.isfinite(float(summaries[name]["median_vdop"])))
                self.assertTrue(math.isfinite(float(summaries[name]["east_mean_error_m"])))
                self.assertTrue(math.isnan(float(summaries[name]["east_error_std_m"])))
            with (output / "epochs.csv").open(newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertAlmostEqual(float(row["hdop"])**2 + float(row["vdop"])**2,
                                   float(row["pdop"])**2, places=9)
            self.assertTrue((output / "residuals_baseline.png").exists())


if __name__ == "__main__":
    unittest.main()
