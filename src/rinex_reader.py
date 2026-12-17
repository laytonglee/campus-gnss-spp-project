"""Small RINEX 3 GPS C1C observation and navigation readers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[DEde][+-]?\d+)?")
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)


@dataclass
class Ephemeris:
    prn: str
    toc: float
    af0: float
    af1: float
    af2: float
    iode: float
    crs: float
    delta_n: float
    m0: float
    cuc: float
    eccentricity: float
    cus: float
    sqrt_a: float
    toe: float
    cic: float
    omega0: float
    cis: float
    i0: float
    crc: float
    arg_perigee: float
    omega_dot: float
    idot: float
    gps_week: int | None = None
    health: int | None = None
    fit_interval_hours: float | None = None


def _numbers(text: str) -> list[float]:
    return [float(value.replace("D", "E").replace("d", "e")) for value in FLOAT_RE.findall(text)]


def gps_seconds(timestamp: datetime) -> float:
    """Treat the RINEX GPS calendar fields as a GPS-timescale duration."""
    return (timestamp.replace(tzinfo=timezone.utc) - GPS_EPOCH).total_seconds()


def parse_nav(path: Path) -> dict[str, list[Ephemeris]]:
    """Read GPS broadcast ephemerides from a RINEX 3 navigation file."""
    lines = path.read_text(errors="replace").splitlines()
    try:
        start = next(index for index, line in enumerate(lines) if "END OF HEADER" in line) + 1
    except StopIteration as exc:
        raise ValueError(f"RINEX navigation header has no END OF HEADER: {path}") from exc

    ephemerides: dict[str, list[Ephemeris]] = {}
    index = start
    while index + 7 < len(lines):
        if not lines[index].startswith("G"):
            index += 1
            continue
        header = lines[index]
        fields = header[:23].split()
        if len(fields) < 7:
            index += 1
            continue
        year, month, day, hour, minute = map(int, fields[1:6])
        second = float(fields[6])
        toc = gps_seconds(datetime(year, month, day, hour, minute, int(second), tzinfo=timezone.utc))
        values = _numbers(header[23:]) + [
            value for line in lines[index + 1:index + 8] for value in _numbers(line)
        ]
        if len(values) < 24:
            index += 8
            continue
        def nav_field(line_offset: int, field_index: int) -> float | None:
            field = lines[index + line_offset][4 + 19 * field_index:4 + 19 * (field_index + 1)].strip()
            return float(field.replace("D", "E")) if field else None

        gps_week = nav_field(5, 2)
        health = nav_field(6, 1)
        fit_interval = nav_field(7, 1)
        eph = Ephemeris(
            prn=header[:3].strip(), toc=toc,
            af0=values[0], af1=values[1], af2=values[2],
            iode=values[3], crs=values[4], delta_n=values[5], m0=values[6],
            cuc=values[7], eccentricity=values[8], cus=values[9], sqrt_a=values[10],
            toe=values[11], cic=values[12], omega0=values[13], cis=values[14],
            i0=values[15], crc=values[16], arg_perigee=values[17],
            omega_dot=values[18], idot=values[19],
            gps_week=int(gps_week) if gps_week is not None else None,
            health=int(health) if health is not None else None,
            fit_interval_hours=fit_interval,
        )
        ephemerides.setdefault(eph.prn, []).append(eph)
        index += 8
    if not ephemerides:
        raise ValueError(f"No GPS ephemerides found in RINEX navigation file: {path}")
    return ephemerides


def parse_obs(path: Path) -> tuple[np.ndarray, dict[str, int], list[dict[str, object]]]:
    """Read GPS C1C pseudoranges from supported RINEX 3 observation records."""
    lines = path.read_text(errors="replace").splitlines()
    observation_types: dict[str, list[str]] = {}
    approximate_position: np.ndarray | None = None
    header_end: int | None = None
    observation_time_system = ""
    current_observation_system = ""
    for index, line in enumerate(lines):
        if "SYS / # / OBS TYPES" in line:
            system = line[:1].strip()
            if system:
                current_observation_system = system
                observation_types.setdefault(system, [])
            if not current_observation_system:
                raise ValueError(f"Observation-type continuation has no system: {path}")
            observation_types[current_observation_system].extend(line[6:60].split())
        if "APPROX POSITION XYZ" in line:
            approximate_position = np.array([float(value) for value in line[:60].split()[:3]])
        if "TIME OF FIRST OBS" in line:
            observation_time_system = line[48:51].strip()
        if "END OF HEADER" in line:
            header_end = index + 1
            break
    if header_end is None or approximate_position is None:
        raise ValueError(f"RINEX observation file is missing required header fields: {path}")
    if "C1C" not in observation_types.get("G", []):
        raise ValueError(f"RINEX observation file has no GPS C1C field: {path}")
    if observation_time_system and observation_time_system != "GPS":
        raise ValueError(f"Unsupported observation time system {observation_time_system!r}: {path}")

    gps_indices = {name: index for index, name in enumerate(observation_types["G"])}
    c1c_index = gps_indices["C1C"]
    epochs: list[dict[str, object]] = []
    index = header_end
    while index < len(lines):
        if not lines[index].startswith(">"):
            index += 1
            continue
        fields = lines[index][1:].split()
        event_flag = int(fields[6])
        if event_flag not in (0, 1):
            raise ValueError(f"Unsupported RINEX observation event flag {event_flag} at line {index + 1}: {path}")
        seconds = float(fields[5])
        timestamp = datetime(
            *(int(field) for field in fields[:5]), tzinfo=timezone.utc,
        ) + timedelta(seconds=seconds)
        satellite_count = int(fields[7])
        pseudoranges: dict[str, float] = {}
        for line in lines[index + 1:index + satellite_count + 1]:
            if not line or line[:3].isspace():
                raise ValueError(f"Unsupported multiline satellite observation at epoch line {index + 1}: {path}")
            if not line.startswith("G"):
                continue
            prn = line[:3].strip()
            field = line[3 + 16 * c1c_index:3 + 16 * (c1c_index + 1)]
            try:
                value = float(field[:14])
            except ValueError:
                continue
            if value > 1e6:
                pseudoranges[prn] = value
        next_index = index + satellite_count + 1
        if next_index < len(lines) and lines[next_index][:3].isspace():
            raise ValueError(f"Unsupported multiline satellite observation at epoch line {index + 1}: {path}")
        epochs.append({
            "time": gps_seconds(timestamp),
            "datetime": timestamp,
            "measurements": pseudoranges,
        })
        index = next_index
    if not epochs:
        raise ValueError(f"No observation epochs found in RINEX file: {path}")
    return approximate_position, gps_indices, epochs
