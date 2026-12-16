"""Satellite measurement preparation and Earth-rotation correction."""

import math

import numpy as np

from constants import C, OMEGA_E
from rinex_reader import Ephemeris
from satellite_clock import satellite_clock_correction
from satellite_position import select_ephemeris, satellite_position, solve_kepler


def prepare_satellite_measurements(
    time_gps: float,
    pseudoranges: dict[str, float],
    ephemerides: dict[str, list[Ephemeris]],
) -> list[tuple[str, np.ndarray, float, float]]:
    """Return (PRN, ECEF, clock seconds, pseudorange metres) for usable GPS."""
    prepared = []
    for prn, pseudorange in pseudoranges.items():
        eph = select_ephemeris(ephemerides, prn, time_gps)
        if eph is None:
            continue
        transmit_time = time_gps - pseudorange / C
        eccentric_anomaly, _ = solve_kepler(eph, transmit_time)
        position = satellite_position(eph, transmit_time, eccentric_anomaly)
        rotation = OMEGA_E * pseudorange / C
        rotation_matrix = np.array([
            [math.cos(rotation), math.sin(rotation), 0],
            [-math.sin(rotation), math.cos(rotation), 0],
            [0, 0, 1],
        ])
        position = rotation_matrix @ position
        clock = satellite_clock_correction(eph, transmit_time, eccentric_anomaly)
        prepared.append((prn, position, clock, pseudorange))
    return prepared
