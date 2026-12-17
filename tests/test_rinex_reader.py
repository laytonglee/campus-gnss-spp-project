import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rinex_reader import parse_obs


class ObservationTimestampTests(unittest.TestCase):
    def test_fractional_seconds_and_rounding_across_minute(self):
        contents = (
            " 1.0 2.0 3.0                                                APPROX POSITION XYZ\n"
            "G    1 C1C                                                  SYS / # / OBS TYPES\n"
            "                                                            END OF HEADER\n"
            "> 2026 12 15 17 05 16.9990000  0  1\n"
            "G05  21133843.483  \n"
            "> 2026 12 15 17 05 59.9999999  0  0\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.obs"
            path.write_text(contents)
            _, _, epochs = parse_obs(path)

        self.assertEqual(epochs[0]["datetime"], datetime(2026, 12, 15, 17, 5, 16, 999000, tzinfo=timezone.utc))
        self.assertEqual(epochs[0]["measurements"], {"G05": 21133843.483})
        self.assertEqual(epochs[1]["datetime"], datetime(2026, 12, 15, 17, 6, tzinfo=timezone.utc))

    def test_observation_type_header_continuation(self):
        types = ["C2W", "L2W", "D2W", "S2W", "C5Q", "L5Q", "D5Q", "S5Q",
                 "C1W", "L1W", "D1W", "S1W", "C2L", "C1C"]
        header1 = ("G   14" + "".join(f" {name:3}" for name in types[:13])).ljust(60) + "SYS / # / OBS TYPES\n"
        header2 = ("      " + "".join(f" {name:3}" for name in types[13:])).ljust(60) + "SYS / # / OBS TYPES\n"
        contents = (
            " 1.0 2.0 3.0                                                APPROX POSITION XYZ\n"
            + header1 + header2
            + "                                                            END OF HEADER\n"
            + "> 2026 12 15 17 05 16.9990000  0  1\n"
            + "G05" + " " * (16 * 13) + f"{21133843.483:14.3f}  " + "\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.obs"
            path.write_text(contents)
            _, indices, epochs = parse_obs(path)
        self.assertEqual(indices["C1C"], 13)
        self.assertEqual(epochs[0]["measurements"]["G05"], 21133843.483)

    def test_unsupported_event_flag_fails_explicitly(self):
        contents = (
            " 1.0 2.0 3.0                                                APPROX POSITION XYZ\n"
            "G    1 C1C                                                  SYS / # / OBS TYPES\n"
            "                                                            END OF HEADER\n"
            "> 2026 12 15 17 05 16.9990000  4  1\n"
            "special event information\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.obs"
            path.write_text(contents)
            with self.assertRaisesRegex(ValueError, "event flag 4"):
                parse_obs(path)

    def test_multiline_satellite_observation_fails_explicitly(self):
        contents = (
            " 1.0 2.0 3.0                                                APPROX POSITION XYZ\n"
            "G    1 C1C                                                  SYS / # / OBS TYPES\n"
            "                                                            END OF HEADER\n"
            "> 2026 12 15 17 05 16.9990000  0  1\n"
            "G05  21133843.483  \n"
            "   continuation\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.obs"
            path.write_text(contents)
            with self.assertRaisesRegex(ValueError, "multiline satellite observation"):
                parse_obs(path)


if __name__ == "__main__":
    unittest.main()
