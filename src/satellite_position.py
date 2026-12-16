"""GPS broadcast ephemeris propagation."""

import math

import numpy as np

from constants import MU, OMEGA_E
from rinex_reader import Ephemeris


def ephemeris_status(eph: Ephemeris, time_gps: float) -> str:
    """Screen GPS health and age against half its broadcast fit interval."""
    if eph.health is None or eph.gps_week is None:
        return "missing_health_or_week"
    if eph.health != 0:
        return "unhealthy"
    fit_hours = eph.fit_interval_hours
    if fit_hours is None or fit_hours == 0:
        fit_hours = 4.0
    if not math.isfinite(fit_hours) or fit_hours < 0:
        return "invalid_fit_interval"
    toe_absolute = eph.gps_week * 604800 + eph.toe
    if abs(time_gps - toe_absolute) > fit_hours * 1800:
        return "outside_fit_interval"
    return "usable"


def select_ephemeris(
    ephemerides: dict[str, list[Ephemeris]], prn: str, time_gps: float
) -> Ephemeris | None:
    candidates = [eph for eph in ephemerides.get(prn, []) if ephemeris_status(eph, time_gps) == "usable"]
    if not candidates:
        return None
    return min(candidates, key=lambda eph: abs(time_gps - (eph.gps_week * 604800 + eph.toe)))


def solve_kepler(eph: Ephemeris, time_gps: float) -> tuple[float, float]:
    """Return eccentric anomaly and wrapped time from ephemeris reference."""
    tk = (time_gps - eph.toe + 302400) % 604800 - 302400
    semi_major_axis = eph.sqrt_a**2
    mean_motion = math.sqrt(MU / semi_major_axis**3) + eph.delta_n
    mean_anomaly = eph.m0 + mean_motion * tk
    eccentric_anomaly = mean_anomaly
    for _ in range(12):
        eccentric_anomaly = mean_anomaly + eph.eccentricity * math.sin(eccentric_anomaly)
    return eccentric_anomaly, tk


def satellite_position(
    eph: Ephemeris, time_gps: float, eccentric_anomaly: float | None = None
) -> np.ndarray:
    """Compute satellite ECEF coordinates from GPS broadcast ephemeris."""
    if eccentric_anomaly is None:
        eccentric_anomaly, tk = solve_kepler(eph, time_gps)
    else:
        _, tk = solve_kepler(eph, time_gps)
    true_anomaly = math.atan2(
        math.sqrt(1 - eph.eccentricity**2) * math.sin(eccentric_anomaly),
        math.cos(eccentric_anomaly) - eph.eccentricity,
    )
    argument = true_anomaly + eph.arg_perigee
    twice_argument = 2 * argument
    corrected_argument = argument + eph.cus * math.sin(twice_argument) + eph.cuc * math.cos(twice_argument)
    radius = (
        eph.sqrt_a**2 * (1 - eph.eccentricity * math.cos(eccentric_anomaly))
        + eph.crs * math.sin(twice_argument) + eph.crc * math.cos(twice_argument)
    )
    inclination = eph.i0 + eph.idot * tk + eph.cis * math.sin(twice_argument) + eph.cic * math.cos(twice_argument)
    x_orbit = radius * math.cos(corrected_argument)
    y_orbit = radius * math.sin(corrected_argument)
    longitude = eph.omega0 + (eph.omega_dot - OMEGA_E) * tk - OMEGA_E * eph.toe
    return np.array([
        x_orbit * math.cos(longitude) - y_orbit * math.cos(inclination) * math.sin(longitude),
        x_orbit * math.sin(longitude) + y_orbit * math.cos(inclination) * math.cos(longitude),
        y_orbit * math.sin(inclination),
    ])
