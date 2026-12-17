import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ubx_clock_diagnostics import RAWX_HEADER, RAWX_MEASUREMENT, clock_changes, read_rawx


def frame(tow, week, status, code, tracking_status=1):
    payload = RAWX_HEADER.pack(tow, week, 18, 1, status, 1)
    payload += RAWX_MEASUREMENT.pack(code, 0, 0, 0, 5, 0, 0, 0, 40, 0, 0, 0, tracking_status, 0)
    body = struct.pack("<BBH", 2, 0x15, len(payload)) + payload
    a = b = 0
    for value in body:
        a = (a + value) & 255
        b = (b + a) & 255
    return b"\xb5\x62" + body + bytes((a, b))


class UbxClockTests(unittest.TestCase):
    def test_clock_reset_and_common_pseudorange_step(self):
        data = frame(234481.038, 2449, 1, 32814314.853)
        data += frame(234482.002, 2449, 3, 22022030.499)
        data += frame(234483.002, 2449, 1, 22022000.0, tracking_status=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.ubx"
            path.write_bytes(data)
            rows = clock_changes(read_rawx(path))
        self.assertTrue(rows[1]["clock_reset"])
        self.assertAlmostEqual(rows[1]["epoch_gap_s"], 0.964)
        self.assertEqual(rows[1]["common_gps_l1_count"], 1)
        self.assertAlmostEqual(rows[1]["median_gps_l1_code_step_m"], -10792284.354)
        self.assertEqual(rows[2]["common_gps_l1_count"], 0)

    def test_bad_checksum_is_reported(self):
        invalid = bytearray(frame(0.0, 2449, 1, 22000000.0))
        invalid[-1] ^= 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.ubx"
            path.write_bytes(invalid + frame(1.0, 2449, 1, 22000000.0))
            with self.assertWarnsRegex(UserWarning, "Skipped 1"):
                epochs = read_rawx(path)
        self.assertEqual(len(epochs), 1)

    def test_unavailable_previous_week_is_not_used_for_gap(self):
        data = frame(0.0, 0, 1, 22000000.0) + frame(234478.038, 2449, 3, 22000000.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.ubx"
            path.write_bytes(data)
            rows = clock_changes(read_rawx(path))
        self.assertTrue(math.isnan(rows[1]["epoch_gap_s"]))
        self.assertEqual(rows[1]["common_gps_l1_count"], 0)


if __name__ == "__main__":
    unittest.main()
