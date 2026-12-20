"""GPS L1 Klobuchar and surface-meteorology Saastamoinen models."""

import math

import numpy as np

from constants import C
WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def geodetic(position: np.ndarray) -> tuple[float, float, float]:
    """Return WGS-84 latitude/longitude in radians and ellipsoidal height."""
    x, y, z = np.asarray(position, dtype=float)
    if not np.all(np.isfinite([x, y, z])) or np.linalg.norm([x, y, z]) < 1e6:
        raise ValueError("A finite, Earth-surface receiver position is required")
    longitude = math.atan2(y, x)
    horizontal = math.hypot(x, y)
    latitude = math.atan2(z, horizontal * (1 - WGS84_E2))
    for _ in range(10):
        radius = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(latitude) ** 2)
        next_latitude = math.atan2(z + WGS84_E2 * radius * math.sin(latitude), horizontal)
        if abs(next_latitude - latitude) < 1e-14:
            latitude = next_latitude
            break
        latitude = next_latitude
    radius = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(latitude) ** 2)
    height = horizontal * math.cos(latitude) + z * math.sin(latitude) - radius * (
        1 - WGS84_E2 * math.sin(latitude) ** 2
    )
    return latitude, longitude, height


def azimuth_elevation(position: np.ndarray, satellite: np.ndarray) -> tuple[float, float]:
    """Return azimuth and elevation in radians using the geodetic local frame."""
    latitude, longitude, _ = geodetic(position)
    # ecef_to_enu uses geocentric latitude; construct the ellipsoidal frame here.
    direction = np.asarray(satellite, dtype=float) - position
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid satellite-receiver geometry")
    sl, cl = math.sin(longitude), math.cos(longitude)
    sp, cp = math.sin(latitude), math.cos(latitude)
    east = -sl * direction[0] + cl * direction[1]
    north = -sp * cl * direction[0] - sp * sl * direction[1] + cp * direction[2]
    up = cp * cl * direction[0] + cp * sl * direction[1] + sp * direction[2]
    return math.atan2(east, north) % (2 * math.pi), math.atan2(up, math.hypot(east, north))


def klobuchar(time_gps: float, latitude: float, longitude: float, azimuth: float,
              elevation: float, alpha: tuple[float, ...], beta: tuple[float, ...]) -> float:
    """Return L1 group delay in metres; angles are radians."""
    if len(alpha) != 4 or len(beta) != 4 or not np.all(np.isfinite((*alpha, *beta))):
        raise ValueError("Klobuchar requires four finite alpha and four finite beta coefficients")
    if not 0 <= elevation <= math.pi / 2:
        raise ValueError("Klobuchar elevation must be between 0 and 90 degrees")
    e = elevation / math.pi
    psi = 0.0137 / (e + 0.11) - 0.022
    phi_i = max(-0.416, min(0.416, latitude / math.pi + psi * math.cos(azimuth)))
    lambda_i = longitude / math.pi + psi * math.sin(azimuth) / math.cos(phi_i * math.pi)
    phi_m = phi_i + 0.064 * math.cos((lambda_i - 1.617) * math.pi)
    local_time = (43200 * lambda_i + time_gps) % 86400
    amplitude = max(0.0, sum(value * phi_m ** n for n, value in enumerate(alpha)))
    period = max(72000.0, sum(value * phi_m ** n for n, value in enumerate(beta)))
    phase = 2 * math.pi * (local_time - 50400) / period
    factor = 1 + 16 * (0.53 - e) ** 3
    delay = 5e-9
    if abs(phase) < 1.57:
        delay += amplitude * (1 - phase**2 / 2 + phase**4 / 24)
    return C * factor * delay


def saastamoinen(latitude: float, height_m: float, elevation: float,
                 pressure_hpa: float, temperature_k: float, humidity: float) -> float:
    """Return slant delay in metres from surface pressure, temperature and relative humidity."""
    if not (0 <= elevation <= math.pi / 2 and pressure_hpa > 0
            and temperature_k > 0 and 0 <= humidity <= 1):
        raise ValueError("Invalid elevation or surface meteorological inputs")
    if not np.all(np.isfinite([latitude, height_m, pressure_hpa, temperature_k, humidity])):
        raise ValueError("Atmospheric inputs must be finite")
    temperature_c = temperature_k - 273.15
    vapour = humidity * 6.108 * math.exp(17.15 * temperature_c / (234.7 + temperature_c))
    denominator = 1 - 0.00266 * math.cos(2 * latitude) - 0.00028 * height_m / 1000
    zenith = 0.0022768 * (pressure_hpa / denominator + (1255 / temperature_k + 0.05) * vapour)
    return zenith / math.sin(max(elevation, math.radians(5)))
