"""Optional independent comparisons; run with uv --with pyrtklib==0.2.7."""

import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from constants import C
from least_squares import solve_epoch
from rinex_reader import parse_nav, parse_obs
from satellite_clock import satellite_clock_correction
from satellite_position import satellite_position, select_ephemeris

if importlib.util.find_spec("pyrtklib") is not None:
    rtklib = importlib.import_module("pyrtklib")
else:
    rtklib = None

DATA = Path(__file__).resolve().parents[1] / "data"


@unittest.skipIf(rtklib is None, "Install the optional PyRTKLIB overlay to run independent comparisons")
class RtklibReferenceTests(unittest.TestCase):
    def test_recorded_broadcast_positions_and_clocks(self):
        nav = parse_nav(DATA / "trajectory_data_from_studyroom_to_dorm.nav")
        epochs = parse_obs(DATA / "trajectory_data_from_studyroom_to_dorm.obs")[2]
        comparisons = 0
        for epoch in (epochs[0], epochs[len(epochs) // 2], epochs[-1]):
            for prn, pseudorange in epoch["measurements"].items():
                eph = select_ephemeris(nav, prn, epoch["time"])
                if eph is None:
                    continue
                reference = rtklib.eph_t()
                for field, value in {
                    "A": eph.sqrt_a**2, "M0": eph.m0, "OMG0": eph.omega0,
                    "OMGd": eph.omega_dot, "omg": eph.arg_perigee, "deln": eph.delta_n,
                    "e": eph.eccentricity, "i0": eph.i0, "idot": eph.idot,
                    "cuc": eph.cuc, "cus": eph.cus, "crc": eph.crc, "crs": eph.crs,
                    "cic": eph.cic, "cis": eph.cis, "toes": eph.toe,
                    "f0": eph.af0, "f1": eph.af1, "f2": eph.af2, "week": eph.gps_week,
                }.items():
                    setattr(reference, field, value)
                reference.sat = rtklib.satid2no(prn)
                reference.toe = rtklib.gpst2time(eph.gps_week, eph.toe)
                reference.toc = rtklib.gpst2time(eph.gps_week, eph.toc - eph.gps_week * 604800)
                time_gps = epoch["time"] - pseudorange / C
                time = rtklib.gpst2time(eph.gps_week, time_gps - eph.gps_week * 604800)
                position = rtklib.Arr1Ddouble(3)
                clock = rtklib.Arr1Ddouble(1)
                variance = rtklib.Arr1Ddouble(1)
                rtklib.eph2pos(time, reference, position, clock, variance)
                np.testing.assert_allclose(satellite_position(eph, time_gps),
                                           [position[i] for i in range(3)], atol=0.001, rtol=0)
                self.assertAlmostEqual(satellite_clock_correction(eph, time_gps), clock[0], delta=1e-12)
                comparisons += 1
        self.assertGreaterEqual(comparisons, 12)

    def test_recorded_receiver_fixes_against_rtklib(self):
        observations, navigation, station = rtklib.obs_t(), rtklib.nav_t(), rtklib.sta_t()
        for extension in ("nav", "obs"):
            path = DATA / f"trajectory_data_from_studyroom_to_dorm.{extension}"
            self.assertEqual(rtklib.readrnx(str(path), 1, "", observations, navigation, station), 1)
        options = rtklib.prcopt_default
        options.mode = rtklib.PMODE_SINGLE
        options.navsys = rtklib.SYS_GPS
        options.ionoopt = rtklib.IONOOPT_OFF
        options.tropopt = rtklib.TROPOPT_OFF
        options.elmin = 0.0
        options.sateph = rtklib.EPHOPT_BRDC
        approximate, _, epochs = parse_obs(DATA / "trajectory_data_from_studyroom_to_dorm.obs")
        ephemerides = parse_nav(DATA / "trajectory_data_from_studyroom_to_dorm.nav")
        first = observations.data[0].time
        index = 0
        initial = np.r_[approximate, 0.0]
        differences = []
        for epoch in epochs:
            self.assertLess(index, observations.n)
            start = index
            time = observations.data[start].time
            while index < observations.n and abs(rtklib.timediff(observations.data[index].time, time)) < 1e-5:
                index += 1
            self.assertAlmostEqual(rtklib.timediff(time, first), epoch["time"] - epochs[0]["time"], delta=0.001)
            position, _, _, _ = solve_epoch(epoch["time"], epoch["measurements"], ephemerides, initial)
            if position is None:
                continue
            initial = position
            count = index - start
            solution = rtklib.sol_t()
            azel = rtklib.Arr1Ddouble(count * 2)
            satellite_status = rtklib.Arr1Dssat_t(rtklib.MAXSAT)
            message = rtklib.Arr1Dchar(256)
            if not rtklib.pntpos(observations.data[start], count, navigation, options, solution,
                                 azel, satellite_status[0], message):
                continue
            own_prns = {prn for prn in epoch["measurements"]
                        if select_ephemeris(ephemerides, prn, epoch["time"]) is not None}
            reference_prns = {f"G{prn:02}" for prn in range(1, 33)
                              if satellite_status[rtklib.satid2no(f"G{prn:02}") - 1].vs}
            if own_prns == reference_prns:
                differences.append(np.linalg.norm(
                    position[:3] - np.array([solution.rr[i] for i in range(3)])
                ))
        self.assertGreaterEqual(len(differences), 1000)
        self.assertLess(differences[0], 10.0)
        self.assertLess(float(np.median(differences)), 5.0)


if __name__ == "__main__":
    unittest.main()
