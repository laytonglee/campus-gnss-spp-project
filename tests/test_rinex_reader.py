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


if __name__ == "__main__":
    unittest.main()
