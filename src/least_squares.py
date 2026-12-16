"""Iterative least-squares SPP solver and local-coordinate conversion."""

import math

import numpy as np

from constants import C
from pseudorange import prepare_satellite_measurements
from rinex_reader import Ephemeris


def solve_epoch(
    time_gps: float,
    pseudoranges: dict[str, float],
    ephemerides: dict[str, list[Ephemeris]],
    initial_state: np.ndarray,
) -> tuple[np.ndarray | None, float, float, int]:
    """Solve [X,Y,Z,receiver clock metres], return solution/RMS/PDOP/count."""
    satellites = prepare_satellite_measurements(time_gps, pseudoranges, ephemerides)
    if len(satellites) < 4:
        return None, math.nan, math.nan, len(satellites)
    state = initial_state.copy()
    for _ in range(10):
        design_rows, residuals = [], []
        for _, satellite, satellite_clock, pseudorange in satellites:
            delta = satellite - state[:3]
            distance = np.linalg.norm(delta)
            predicted = distance + state[3] - C * satellite_clock
            design_rows.append(np.r_[-delta / distance, 1.0])
            residuals.append(pseudorange - predicted)
        design = np.asarray(design_rows)
        residuals_array = np.asarray(residuals)
        update = np.linalg.lstsq(design, residuals_array, rcond=None)[0]
        state += update
        if np.linalg.norm(update[:3]) < 1e-4:
            break
    covariance_geometry = np.linalg.inv(design.T @ design)
    pdop = math.sqrt(max(0.0, np.trace(covariance_geometry[:3, :3])))
    rms = math.sqrt(float(np.mean(residuals_array**2)))
    return state, rms, pdop, len(satellites)


def ecef_to_enu(delta: np.ndarray, reference: np.ndarray) -> np.ndarray:
    x, y, z = reference
    longitude = math.atan2(y, x)
    latitude = math.atan2(z, math.hypot(x, y))
    sl, cl = math.sin(longitude), math.cos(longitude)
    sp, cp = math.sin(latitude), math.cos(latitude)
    return np.array([
        -sl * delta[0] + cl * delta[1],
        -sp * cl * delta[0] - sp * sl * delta[1] + cp * delta[2],
        cp * cl * delta[0] + cp * sl * delta[1] + sp * delta[2],
    ])
