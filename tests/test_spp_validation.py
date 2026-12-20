import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import add_clock_diagnostics
from constants import C, F_REL, MU, OMEGA_E
from atmosphere import geodetic
from least_squares import horizontal_vertical_dop, solve_epoch
from pseudorange import prepare_satellite_measurements
from rinex_reader import Ephemeris, parse_nav, parse_obs
from satellite_clock import satellite_clock_correction
from satellite_position import ephemeris_status, satellite_position, select_ephemeris, solve_kepler


def make_ephemeris():
    return Ephemeris(
        prn="G01", toc=2200 * 604800 + 100000, af0=0, af1=0, af2=0,
        iode=0, crs=0, delta_n=0, m0=0, cuc=0, eccentricity=0.03, cus=0,
        sqrt_a=math.sqrt(26560000), toe=100000, cic=0, omega0=0.8, cis=0,
        i0=0.95, crc=0, arg_perigee=0.4, omega_dot=0, idot=0,
        gps_week=2200, health=0, fit_interval_hours=4,
    )


def rotation_z(angle):
    return np.array([[math.cos(angle), -math.sin(angle), 0],
                     [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])


def rotation_x(angle):
    return np.array([[1, 0, 0], [0, math.cos(angle), -math.sin(angle)],
                     [0, math.sin(angle), math.cos(angle)]])


class SatelliteOrbitTests(unittest.TestCase):
    def test_kepler_converges_and_rejects_invalid_elements(self):
        for eccentricity, mean in ((0.0, 0.4), (0.03, -1.2), (0.9, 0.5)):
            eph = replace(make_ephemeris(), eccentricity=eccentricity, m0=mean)
            anomaly, tk = solve_kepler(eph, eph.toc)
            self.assertAlmostEqual(tk, 0.0)
            self.assertAlmostEqual(anomaly - eccentricity * math.sin(anomaly), mean, places=12)
        for invalid in (-0.1, 1.0, float("nan")):
            with self.subTest(eccentricity=invalid), self.assertRaises(ValueError):
                solve_kepler(replace(make_ephemeris(), eccentricity=invalid), make_ephemeris().toc)
        with self.assertRaises(ValueError):
            solve_kepler(replace(make_ephemeris(), sqrt_a=0.0), make_ephemeris().toc)

    def test_kepler_reports_failure_when_iteration_cannot_converge(self):
        eph = replace(make_ephemeris(), eccentricity=0.5)
        with patch("satellite_position.math.sin", return_value=1.0), \
             patch("satellite_position.math.cos", return_value=1.0), \
             self.assertRaisesRegex(RuntimeError, "Kepler equation did not converge"):
            solve_kepler(eph, eph.toc)

    def test_satellite_clock_polynomial_relativity_and_week_wrap(self):
        eph = replace(make_ephemeris(), af0=1e-4, af1=2e-12, af2=-3e-18)
        anomaly = 1.2
        dt = 45.0
        expected = eph.af0 + eph.af1 * dt + eph.af2 * dt**2 + F_REL * eph.eccentricity * eph.sqrt_a * math.sin(anomaly)
        self.assertAlmostEqual(satellite_clock_correction(eph, eph.toc + dt, anomaly), expected, places=16)
        self.assertAlmostEqual(satellite_clock_correction(eph, eph.toc + 604800 + dt, anomaly), expected, places=16)

    def test_broadcast_orbit_against_independent_numerical_integration(self):
        eph = make_ephemeris()
        semi_major = eph.sqrt_a**2
        orientation = rotation_z(eph.omega0 - OMEGA_E * eph.toe) @ rotation_x(eph.i0) @ rotation_z(eph.arg_perigee)
        position = orientation @ np.array([semi_major * (1 - eph.eccentricity), 0, 0])
        velocity = orientation @ np.array([0, math.sqrt(MU * (1 + eph.eccentricity) /
                                                       (semi_major * (1 - eph.eccentricity))), 0])
        state = np.r_[position, velocity]

        def derivative(vector):
            return np.r_[vector[3:], -MU * vector[:3] / np.linalg.norm(vector[:3])**3]

        step = 2.0
        for _ in range(900):
            k1 = derivative(state)
            k2 = derivative(state + step * k1 / 2)
            k3 = derivative(state + step * k2 / 2)
            k4 = derivative(state + step * k3)
            state += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        expected = rotation_z(-OMEGA_E * 1800) @ state[:3]
        actual = satellite_position(eph, eph.toc + 1800)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0.02)

    def test_health_fit_and_absolute_week_screening(self):
        eph = make_ephemeris()
        self.assertEqual(ephemeris_status(eph, eph.toc + 7200), "usable")
        self.assertEqual(ephemeris_status(eph, eph.toc + 7201), "outside_fit_interval")
        self.assertEqual(ephemeris_status(eph, eph.toc + 604800), "outside_fit_interval")
        self.assertEqual(ephemeris_status(replace(eph, health=1), eph.toc), "unhealthy")
        self.assertEqual(ephemeris_status(replace(eph, health=None), eph.toc), "missing_health_or_week")
        self.assertIsNone(select_ephemeris({"G01": [replace(eph, health=1)]}, "G01", eph.toc))
        default_fit = replace(eph, fit_interval_hours=None)
        self.assertEqual(ephemeris_status(default_fit, eph.toc + 7201), "outside_fit_interval")

    def test_recorded_nav_contains_week_health_and_fit(self):
        nav = parse_nav(Path(__file__).resolve().parents[1] / "data" / "trajectory_data_from_studyroom_to_dorm.nav")
        self.assertEqual((nav["G05"][0].gps_week, nav["G05"][0].health,
                          nav["G05"][0].fit_interval_hours), (2449, 0, 4))

    def test_recorded_orbit_against_independent_bisection_and_rotation(self):
        data = Path(__file__).resolve().parents[1] / "data"
        eph = parse_nav(data / "trajectory_data_from_studyroom_to_dorm.nav")["G05"][0]
        epoch = parse_obs(data / "trajectory_data_from_studyroom_to_dorm.obs")[2][0]
        time_gps = epoch["time"] - epoch["measurements"]["G05"] / C
        tk = (time_gps - eph.toe + 302400) % 604800 - 302400
        a = eph.sqrt_a**2
        mean = eph.m0 + (math.sqrt(MU / a**3) + eph.delta_n) * tk
        low, high = mean - eph.eccentricity, mean + eph.eccentricity
        for _ in range(60):
            middle = (low + high) / 2
            if middle - eph.eccentricity * math.sin(middle) < mean:
                low = middle
            else:
                high = middle
        eccentric = (low + high) / 2
        true = math.atan2(math.sqrt(1 - eph.eccentricity**2) * math.sin(eccentric),
                          math.cos(eccentric) - eph.eccentricity)
        phi = true + eph.arg_perigee
        u = phi + eph.cuc * math.cos(2 * phi) + eph.cus * math.sin(2 * phi)
        radius = a * (1 - eph.eccentricity * math.cos(eccentric)) + eph.crc * math.cos(2 * phi) + eph.crs * math.sin(2 * phi)
        inclination = eph.i0 + eph.idot * tk + eph.cic * math.cos(2 * phi) + eph.cis * math.sin(2 * phi)
        longitude = eph.omega0 + (eph.omega_dot - OMEGA_E) * tk - OMEGA_E * eph.toe
        expected = rotation_z(longitude) @ rotation_x(inclination) @ np.array(
            [radius * math.cos(u), radius * math.sin(u), 0]
        )
        np.testing.assert_allclose(satellite_position(eph, time_gps), expected, rtol=0, atol=0.001)

    def test_transmit_time_corrects_satellite_clock(self):
        eph = make_ephemeris()
        transmit = eph.toc - 22000000 / C - 0.0004
        with patch("pseudorange.select_ephemeris", return_value=eph), \
             patch("pseudorange.satellite_clock_correction", return_value=0.0004), \
             patch("pseudorange.satellite_position", return_value=np.ones(3)) as position:
            prepare_satellite_measurements(eph.toc, {"G01": 22000000.0}, {"G01": [eph]})
        self.assertAlmostEqual(position.call_args.args[1], transmit, places=6)


class PositionSolutionTests(unittest.TestCase):
    def test_large_clock_bias_and_final_residual(self):
        receiver = np.array([-2321145.0, 5391260.0, 2487332.0])
        bias = 12_000_000.0
        directions = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                               [-1, -1, 0.5], [0.4, -0.5, -1], [1, -1, 1]], dtype=float)
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        satellites = []
        for index, direction in enumerate(directions):
            position = receiver + 22000000 * direction
            sat_clock = (index - 2) * 1e-5
            sagnac = OMEGA_E / C * (position[0] * receiver[1] - position[1] * receiver[0])
            pseudorange = np.linalg.norm(position - receiver) + sagnac + bias - C * sat_clock
            pseudorange += [2.0, -1.0, 0.5, -2.0, 1.0, -0.5][index]
            satellites.append((f"G{index + 1:02d}", position, sat_clock, pseudorange))
        with patch("least_squares.prepare_satellite_measurements", return_value=satellites):
            result, rms, pdop, count = solve_epoch(0, {}, {}, np.r_[receiver + [100, -200, 300], 0])
        self.assertIsNotNone(result)
        self.assertLess(np.linalg.norm(result[:3] - receiver), 10)
        self.assertLess(abs(result[3] - bias), 10)
        errors = []
        for _, pos, sat_clock, pseudorange in satellites:
            sagnac = OMEGA_E / C * (pos[0] * result[1] - pos[1] * result[0])
            errors.append(pseudorange - (np.linalg.norm(pos - result[:3]) + sagnac + result[3] - C * sat_clock))
        self.assertAlmostEqual(rms, math.sqrt(float(np.mean(np.square(errors)))), places=9)
        design = []
        for _, pos, _, _ in satellites:
            delta = pos - result[:3]
            row = -delta / np.linalg.norm(delta) + OMEGA_E / C * np.array([-pos[1], pos[0], 0])
            design.append(np.r_[row, 1.0])
        covariance = np.linalg.inv(np.asarray(design).T @ np.asarray(design))
        expected_pdop = math.sqrt(float(np.trace(covariance[:3, :3])))
        self.assertAlmostEqual(pdop, expected_pdop, places=10)
        hdop, vdop = horizontal_vertical_dop(satellites, result)
        latitude, longitude, _ = geodetic(result[:3])
        up = np.array([math.cos(latitude) * math.cos(longitude),
                       math.cos(latitude) * math.sin(longitude), math.sin(latitude)])
        expected_vdop = math.sqrt(float(up @ covariance[:3, :3] @ up))
        self.assertAlmostEqual(vdop, expected_vdop, places=10)
        self.assertAlmostEqual(hdop**2 + vdop**2, pdop**2, places=9)
        self.assertEqual(count, 6)

    def test_rejects_singular_geometry(self):
        satellite = np.array([20000000.0, 10000000.0, 15000000.0])
        satellites = [(f"G{i:02d}", satellite, 0.0, 23000000.0) for i in range(4)]
        diagnostics = {}
        with patch("least_squares.prepare_satellite_measurements", return_value=satellites):
            solution, rms, pdop, count = solve_epoch(0, {}, {}, np.array([1., 2., 3., 0.]), diagnostics)
        self.assertIsNone(solution)
        self.assertTrue(math.isnan(rms) and math.isnan(pdop))
        self.assertEqual(diagnostics, {"singular_or_ill_conditioned_geometry": 1})
        self.assertEqual(count, 4)
        with self.assertRaisesRegex(ValueError, "singular or ill-conditioned"):
            horizontal_vertical_dop(satellites, np.array([1., 2., 3., 0.]))

    def test_rejects_nonconvergence(self):
        satellites = [("G01", np.ones(3), 0.0, 1.0)] * 4
        diagnostics = {}
        with patch("least_squares.prepare_satellite_measurements", return_value=satellites), \
             patch("least_squares._linearize", return_value=(np.eye(4), np.ones(4))):
            solution, _, _, _ = solve_epoch(0, {}, {}, np.zeros(4), diagnostics)
        self.assertIsNone(solution)
        self.assertEqual(diagnostics, {"not_converged": 1})

    def test_clock_diagnostics_compare_common_observations(self):
        rows = [
            {"fixed": 1, "time_gps": "start", "clock_bias_m": 100.0},
            {"fixed": 1, "time_gps": "end", "clock_bias_m": 400.0},
        ]
        epochs = [
            {"time": 1.0, "measurements": {"G01": 1000., "G02": 2000.}},
            {"time": 4.0, "measurements": {"G01": 1301., "G02": 2299.}},
        ]
        summary = add_clock_diagnostics(rows, epochs)
        self.assertEqual(rows[1]["epoch_gap_s"], 3.0)
        self.assertEqual(rows[1]["clock_step_m"], 300.0)
        self.assertEqual(rows[1]["common_code_step_m"], 300.0)
        self.assertIn("300.000 m", summary)


if __name__ == "__main__":
    unittest.main()
