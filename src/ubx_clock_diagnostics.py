"""Inspect u-blox RXM-RAWX clock-reset flags and GPS code changes."""

import argparse
import csv
import math
import struct
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from safe_paths import project_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAWX_HEADER = struct.Struct("<dHbBBB2x")
RAWX_MEASUREMENT = struct.Struct("<ddfBBBBHBBBBBB")


@dataclass
class RawxEpoch:
    week: int
    tow: float
    receiver_status: int
    gps_l1_codes: dict[str, float]


def read_rawx(path: Path) -> list[RawxEpoch]:
    """Read checksum-valid RAWX v1 frames, warning about corrupt UBX frames."""
    data = path.read_bytes()
    epochs = []
    offset = 0
    bad_frames = 0
    while True:
        start = data.find(b"\xb5\x62", offset)
        if start < 0:
            break
        if start + 8 > len(data):
            bad_frames += 1
            break
        message_class, message_id, length = struct.unpack_from("<BBH", data, start + 2)
        payload_end = start + 6 + length
        if payload_end + 2 > len(data):
            bad_frames += 1
            offset = start + 2
            continue
        checksum_a = checksum_b = 0
        for value in data[start + 2:payload_end]:
            checksum_a = (checksum_a + value) & 0xFF
            checksum_b = (checksum_b + checksum_a) & 0xFF
        if data[payload_end:payload_end + 2] != bytes((checksum_a, checksum_b)):
            bad_frames += 1
            offset = start + 2
            continue
        offset = payload_end + 2
        if (message_class, message_id) != (0x02, 0x15):
            continue
        payload = data[start + 6:payload_end]
        if len(payload) < RAWX_HEADER.size:
            raise ValueError(f"Truncated RXM-RAWX header at byte {start}")
        tow, week, _, count, status, version = RAWX_HEADER.unpack_from(payload)
        if version != 1:
            raise ValueError(f"Unsupported RXM-RAWX version {version} at byte {start}")
        if len(payload) != RAWX_HEADER.size + count * RAWX_MEASUREMENT.size:
            raise ValueError(f"Invalid RXM-RAWX measurement length at byte {start}")
        gps_codes = {}
        for index in range(count):
            measurement = RAWX_MEASUREMENT.unpack_from(payload, RAWX_HEADER.size + index * RAWX_MEASUREMENT.size)
            code, _, _, constellation, satellite, signal = measurement[:6]
            tracking_status = measurement[12]
            if constellation == 0 and signal == 0 and tracking_status & 1 and math.isfinite(code):
                gps_codes[f"G{satellite:02d}"] = code
        epochs.append(RawxEpoch(week, tow, status, gps_codes))
    if bad_frames:
        warnings.warn(f"Skipped {bad_frames} invalid or truncated UBX frames in {path}", stacklevel=2)
    if not epochs:
        raise ValueError(f"No valid RXM-RAWX frames found in {path}")
    return epochs


def clock_changes(epochs: list[RawxEpoch]) -> list[dict[str, object]]:
    """Calculate adjacent raw GPS L1 pseudorange changes and reset flags."""
    rows = []
    for index, epoch in enumerate(epochs):
        gap = code_step = math.nan
        common_count = 0
        if index and epoch.week > 0 and epochs[index - 1].week > 0:
            previous = epochs[index - 1]
            gap = (epoch.week - previous.week) * 604800 + epoch.tow - previous.tow
            common = epoch.gps_l1_codes.keys() & previous.gps_l1_codes.keys()
            common_count = len(common)
            if common:
                code_step = median(epoch.gps_l1_codes[prn] - previous.gps_l1_codes[prn] for prn in common)
        rows.append({
            "gps_week": epoch.week,
            "receiver_tow_s": epoch.tow,
            "clock_reset": bool(epoch.receiver_status & 2),
            "epoch_gap_s": gap,
            "common_gps_l1_count": common_count,
            "median_gps_l1_code_step_m": code_step,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ubx", type=project_path, default=PROJECT_ROOT / "data" / "trajectory_data_from_studyroom_to_dorm.ubx")
    parser.add_argument("--week", type=int, required=True, help="GPS week to inspect")
    parser.add_argument("--tow", type=float, required=True, help="Receiver time of week in seconds")
    parser.add_argument("--window", type=float, default=5.0, help="Seconds on either side of the requested time")
    args = parser.parse_args()
    if args.window < 0 or not math.isfinite(args.window) or not math.isfinite(args.tow):
        parser.error("--tow and --window must be finite, and --window must be nonnegative")
    rows = [row for row in clock_changes(read_rawx(args.ubx))
            if row["gps_week"] == args.week and abs(row["receiver_tow_s"] - args.tow) <= args.window]
    if not rows:
        raise ValueError(f"No RAWX epochs in GPS week {args.week} near TOW {args.tow}")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
