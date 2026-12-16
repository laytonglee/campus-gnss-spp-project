"""GPS satellite clock correction from broadcast clock parameters."""

import math

from rinex_reader import Ephemeris
from satellite_position import solve_kepler
from constants import F_REL


def satellite_clock_correction(
    eph: Ephemeris, time_gps: float, eccentric_anomaly: float | None = None
) -> float:
    """Return satellite clock correction in seconds, including relativity."""
    if eccentric_anomaly is None:
        eccentric_anomaly, _ = solve_kepler(eph, time_gps)
    dt = (time_gps - eph.toc + 302400) % 604800 - 302400
    relativistic = F_REL * eph.eccentricity * eph.sqrt_a * math.sin(eccentric_anomaly)
    return eph.af0 + eph.af1 * dt + eph.af2 * dt**2 + relativistic
