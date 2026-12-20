"""Opt-in satellite selection, atmosphere and weighted SPP experiments."""

import math
from dataclasses import dataclass

import numpy as np

from atmosphere import azimuth_elevation, geodetic, klobuchar, saastamoinen
from least_squares import MAX_GEOMETRY_CONDITION, _linearize
from pseudorange import prepare_satellite_measurements


@dataclass(frozen=True)
class Experiment:
    name: str
    mask_deg: float = 0.0
    weighting: str = "none"
    ionosphere: bool = False
    troposphere: bool = False
    outliers: bool = False
    alpha: tuple[float, ...] | None = None
    beta: tuple[float, ...] | None = None
    pressure_hpa: float = 1013.25
    temperature_k: float = 293.15
    humidity: float = 0.5

    def __post_init__(self) -> None:
        if not math.isfinite(self.mask_deg) or not 0 <= self.mask_deg < 90:
            raise ValueError("Elevation mask must be in [0, 90) degrees")
        if self.weighting not in ("none", "elevation"):
            raise ValueError("Unknown weighting model")
        if self.ionosphere and (self.alpha is None or self.beta is None):
            raise ValueError("Klobuchar coefficients are required")


def solve_experiment(time_gps: float, pseudoranges: dict, ephemerides: dict,
                     initial_state: np.ndarray, config: Experiment):
    """Return state, PDOP, satellite diagnostics, used count, and status."""
    satellites = prepare_satellite_measurements(time_gps, pseudoranges, ephemerides)
    state = np.asarray(initial_state, dtype=float).copy()
    if state.shape != (4,) or not np.all(np.isfinite(state)):
        raise ValueError("initial_state must contain four finite values")
    excluded: set[str] = set()

    def linearize(current):
        selected = []
        angles = []
        for item in satellites:
            azimuth, elevation = azimuth_elevation(current[:3], item[1])
            if elevation >= math.radians(config.mask_deg) and item[0] not in excluded:
                selected.append(item)
                angles.append((azimuth, elevation))
        if len(selected) < 4:
            return selected, angles, None, None, None
        design, residuals = _linearize(selected, current)
        latitude, longitude, height = geodetic(current[:3])
        weights = []
        for index, (azimuth, elevation) in enumerate(angles):
            if config.ionosphere:
                residuals[index] -= klobuchar(time_gps, latitude, longitude, azimuth,
                                               elevation, config.alpha, config.beta)
            if config.troposphere:
                residuals[index] -= saastamoinen(latitude, height, elevation, config.pressure_hpa,
                                                   config.temperature_k, config.humidity)
            weights.append(math.sin(elevation) ** 2 if config.weighting == "elevation" else 1.0)
        return selected, angles, design, residuals, np.asarray(weights)

    try:
        while True:
            for _ in range(20):
                selected, angles, design, residuals, weights = linearize(state)
                if design is None:
                    return None, math.nan, [], len(selected), "insufficient_satellites"
                if np.any(weights <= 0):
                    return None, math.nan, [], len(selected), "zero_weight"
                weighted_design = design * np.sqrt(weights)[:, None]
                update, _, rank, singular = np.linalg.lstsq(
                    weighted_design, residuals * np.sqrt(weights), rcond=None
                )
                if rank < 4 or singular[0] / singular[-1] > MAX_GEOMETRY_CONDITION:
                    return None, math.nan, [], len(selected), "singular_or_ill_conditioned_geometry"
                state += update
                if not np.all(np.isfinite(state)):
                    return None, math.nan, [], len(selected), "nonfinite_solution"
                if np.linalg.norm(state[:3]) < 1e6:
                    return None, math.nan, [], len(selected), "invalid_receiver_position"
                if np.linalg.norm(update) < 1e-4:
                    break
            else:
                return None, math.nan, [], len(selected), "not_converged"
            selected, angles, design, residuals, weights = linearize(state)
            if design is None:
                return None, math.nan, [], len(selected), "insufficient_satellites"
            weighted_design = design * np.sqrt(weights)[:, None]
            u, singular, _ = np.linalg.svd(weighted_design, full_matrices=False)
            if singular[-1] <= 0 or singular[0] / singular[-1] > MAX_GEOMETRY_CONDITION:
                return None, math.nan, [], len(selected), "singular_or_ill_conditioned_geometry"
            dof = len(selected) - 4
            weighted_residuals = residuals * np.sqrt(weights)
            standardized = np.full(len(selected), np.nan)
            if dof > 0:
                variance = float(weighted_residuals @ weighted_residuals) / dof
                leverage = np.sum(u**2, axis=1)
                denominator = np.sqrt(np.maximum(0, variance * (1 - leverage)))
                roundoff = 100 * np.finfo(float).eps * max(abs(item[3]) for item in selected)
                if math.sqrt(variance) > roundoff:
                    np.divide(weighted_residuals, denominator, out=standardized, where=denominator > roundoff)
            if config.outliers and dof > 1 and np.any(np.isfinite(standardized)):
                worst = int(np.nanargmax(np.abs(standardized)))
                if abs(standardized[worst]) > 3:
                    excluded.add(selected[worst][0])
                    continue
            _, geometry_singular, vh = np.linalg.svd(design, full_matrices=False)
            covariance = (vh.T / geometry_singular**2) @ vh
            pdop = math.sqrt(float(np.trace(covariance[:3, :3])))
            details = [
                {"prn": item[0], "azimuth_deg": math.degrees(angle[0]),
                 "elevation_deg": math.degrees(angle[1]), "weight": float(weight),
                 "residual_m": float(residual), "standardized_residual": float(standard)}
                for item, angle, weight, residual, standard
                in zip(selected, angles, weights, residuals, standardized)
            ]
            return state, pdop, details, len(selected), ",".join(sorted(excluded))
    except np.linalg.LinAlgError:
        return None, math.nan, [], len(selected), "linear_algebra_failure"
