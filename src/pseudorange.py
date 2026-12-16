"""Satellite measurement preparation and Earth-rotation correction."""

import numpy as np

from constants import C
from rinex_reader import Ephemeris
from satellite_clock import satellite_clock_correction
from satellite_position import ephemeris_status, select_ephemeris, satellite_position, solve_kepler


def prepare_satellite_measurements(
    time_gps: float,
    pseudoranges: dict[str, float],
    ephemerides: dict[str, list[Ephemeris]],
    diagnostics: dict[str, int] | None = None,
) -> list[tuple[str, np.ndarray, float, float]]:
    """Return GPS transmit-time ECEF, satellite clock seconds and code metres."""
    prepared = []
    for prn, pseudorange in pseudoranges.items():
        eph = select_ephemeris(ephemerides, prn, time_gps)
        if eph is None:
            if diagnostics is not None:
                candidates = ephemerides.get(prn, [])
                reasons = {ephemeris_status(candidate, time_gps) for candidate in candidates}
                reason = "missing_ephemeris" if not candidates else ",".join(sorted(reasons))
                diagnostics[reason] = diagnostics.get(reason, 0) + 1
            continue
        transmit_time = time_gps - pseudorange / C
        transmit_time -= satellite_clock_correction(eph, transmit_time)
        eccentric_anomaly, _ = solve_kepler(eph, transmit_time)
        position = satellite_position(eph, transmit_time, eccentric_anomaly)
        clock = satellite_clock_correction(eph, transmit_time, eccentric_anomaly)
        prepared.append((prn, position, clock, pseudorange))
    return prepared
