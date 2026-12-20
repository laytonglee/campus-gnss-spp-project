"""Iterative least-squares SPP solver and local-coordinate conversion."""

import math
import logging

import numpy as np

from atmosphere import geodetic
from constants import C, OMEGA_E
from pseudorange import prepare_satellite_measurements
from rinex_reader import Ephemeris

LOGGER = logging.getLogger(__name__)
MAX_GEOMETRY_CONDITION = 1e8


def _linearize(
    satellites: list[tuple[str, np.ndarray, float, float]], state: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    design_rows, residuals = [], []
    for _, satellite, satellite_clock, pseudorange in satellites:
        delta = satellite - state[:3]
        distance = np.linalg.norm(delta)
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Invalid satellite-receiver geometry")
        # First-order Earth rotation uses geometric range, not code range,
        # which contains the potentially very large receiver clock bias.
        sagnac = OMEGA_E / C * (satellite[0] * state[1] - satellite[1] * state[0])
        derivative = -delta / distance + OMEGA_E / C * np.array([-satellite[1], satellite[0], 0])
        predicted = distance + sagnac + state[3] - C * satellite_clock
        design_rows.append(np.r_[derivative, 1.0])
        residuals.append(pseudorange - predicted)
    return np.asarray(design_rows), np.asarray(residuals)


def solve_epoch(
    time_gps: float,
    pseudoranges: dict[str, float],
    ephemerides: dict[str, list[Ephemeris]],
    initial_state: np.ndarray,
    diagnostics: dict[str, int] | None = None,
    ephemeris_diagnostics: dict[str, int] | None = None,
) -> tuple[np.ndarray | None, float, float, int]:
    """Solve [X,Y,Z,receiver clock metres], return solution/RMS/PDOP/count."""
    satellites = prepare_satellite_measurements(time_gps, pseudoranges, ephemerides, ephemeris_diagnostics)
    def reject(reason: str) -> tuple[None, float, float, int]:
        if diagnostics is not None:
            diagnostics[reason] = diagnostics.get(reason, 0) + 1
        else:
            LOGGER.warning("SPP epoch %.3f rejected: %s (%d satellites)", time_gps, reason, len(satellites))
        return None, math.nan, math.nan, len(satellites)

    if len(satellites) < 4:
        return reject("insufficient_usable_satellites")
    state = np.asarray(initial_state, dtype=float).copy()
    if state.shape != (4,) or not np.all(np.isfinite(state)):
        raise ValueError("initial_state must contain four finite values")
    try:
        for _ in range(10):
            design, residuals = _linearize(satellites, state)
            update, _, rank, singular_values = np.linalg.lstsq(design, residuals, rcond=None)
            if rank < 4 or singular_values[0] / singular_values[-1] > MAX_GEOMETRY_CONDITION:
                return reject("singular_or_ill_conditioned_geometry")
            state += update
            if not np.all(np.isfinite(state)):
                return reject("nonfinite_solution")
            if np.linalg.norm(update) < 1e-4:
                break
        else:
            return reject("not_converged")
        design, residuals = _linearize(satellites, state)
        _, singular_values, vh = np.linalg.svd(design, full_matrices=False)
        if singular_values[-1] <= 0 or singular_values[0] / singular_values[-1] > MAX_GEOMETRY_CONDITION:
            return reject("singular_or_ill_conditioned_geometry")
        covariance_geometry = (vh.T / singular_values**2) @ vh
    except np.linalg.LinAlgError:
        return reject("linear_algebra_failure")
    pdop = math.sqrt(float(np.trace(covariance_geometry[:3, :3])))
    rms = math.sqrt(float(np.mean(residuals**2)))
    return state, rms, pdop, len(satellites)


def horizontal_vertical_dop(
    satellites: list[tuple[str, np.ndarray, float, float]], state: np.ndarray
) -> tuple[float, float]:
    """Return unweighted HDOP and VDOP in the receiver's geodetic local frame."""
    design, _ = _linearize(satellites, state)
    _, singular, vh = np.linalg.svd(design, full_matrices=False)
    if len(singular) < 4 or singular[-1] <= 0 or singular[0] / singular[-1] > MAX_GEOMETRY_CONDITION:
        raise ValueError("Cannot calculate DOP for singular or ill-conditioned geometry")
    covariance = (vh.T / singular**2) @ vh
    latitude, longitude, _ = geodetic(state[:3])
    sl, cl = math.sin(longitude), math.cos(longitude)
    sp, cp = math.sin(latitude), math.cos(latitude)
    rotation = np.array([[-sl, cl, 0], [-sp * cl, -sp * sl, cp],
                         [cp * cl, cp * sl, sp]])
    local_covariance = rotation @ covariance[:3, :3] @ rotation.T
    return (math.sqrt(float(local_covariance[0, 0] + local_covariance[1, 1])),
            math.sqrt(float(local_covariance[2, 2])))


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
