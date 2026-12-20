"""Run controlled GPS SPP experiments without changing the baseline pipeline."""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from atmosphere import geodetic
from experimental_solver import Experiment, solve_experiment
from least_squares import _linearize, horizontal_vertical_dop, solve_epoch
from pseudorange import prepare_satellite_measurements
from rinex_reader import parse_nav, parse_obs
from safe_paths import project_path

ROOT = Path(__file__).resolve().parents[1]


def read_reference(path: Path) -> dict[float, np.ndarray]:
    """Read exact GPS-seconds/ECEF reference observations, with no interpolation."""
    reference = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"time_gps_seconds", "x_m", "y_m", "z_m"}.issubset(reader.fieldnames or []):
            raise ValueError("Reference CSV requires time_gps_seconds,x_m,y_m,z_m")
        for row in reader:
            timestamp = float(row["time_gps_seconds"])
            position = np.array([float(row[key]) for key in ("x_m", "y_m", "z_m")])
            if not math.isfinite(timestamp) or not np.all(np.isfinite(position)):
                raise ValueError("Reference times and coordinates must be finite")
            if timestamp in reference:
                raise ValueError(f"Duplicate reference time: {timestamp}")
            geodetic(position)
            reference[timestamp] = position
    if not reference:
        raise ValueError("Reference CSV has no observations")
    return reference


def reference_enu(position: np.ndarray, reference: np.ndarray) -> np.ndarray:
    latitude, longitude, _ = geodetic(reference)
    sl, cl = math.sin(longitude), math.cos(longitude)
    sp, cp = math.sin(latitude), math.cos(latitude)
    rotation = np.array([[-sl, cl, 0], [-sp * cl, -sp * sl, cp],
                         [cp * cl, cp * sl, sp]])
    return rotation @ (position - reference)


def reference_error_statistics(errors: np.ndarray) -> dict[str, float]:
    """Summarize signed ENU errors and horizontal/3D error magnitudes."""
    if errors.ndim != 2 or errors.shape[1] != 3 or not np.all(np.isfinite(errors)):
        raise ValueError("Reference errors must be a finite array with shape (n, 3)")
    count = len(errors)
    stats = {}
    for index, axis in enumerate(("east", "north", "up")):
        values = errors[:, index]
        stats[f"{axis}_mean_error_m"] = float(np.mean(values)) if count else math.nan
        stats[f"{axis}_error_std_m"] = float(np.std(values, ddof=1)) if count > 1 else math.nan
        stats[f"{axis}_rmse_m"] = math.sqrt(float(np.mean(values**2))) if count else math.nan
    for name, dimensions in (("horizontal", 2), ("3d", 3)):
        magnitudes = np.linalg.norm(errors[:, :dimensions], axis=1)
        stats[f"{name}_mean_error_m"] = float(np.mean(magnitudes)) if count else math.nan
        stats[f"{name}_rmse_m"] = math.sqrt(float(np.mean(magnitudes**2))) if count else math.nan
    return stats


def configurations(coefficients: dict | None) -> list[Experiment]:
    configs = [Experiment(f"mask_{mask}", mask_deg=mask) for mask in (0, 5, 10, 15, 20, 30)]
    configs += [
        Experiment("wls_0", weighting="elevation"),
        Experiment("wls_10", mask_deg=10, weighting="elevation"),
        Experiment("wls_15", mask_deg=15, weighting="elevation"),
        Experiment("outliers", outliers=True),
        Experiment("troposphere", troposphere=True),
    ]
    if coefficients is not None:
        alpha, beta = tuple(coefficients["alpha"]), tuple(coefficients["beta"])
        if len(alpha) != 4 or len(beta) != 4 or not np.all(np.isfinite((*alpha, *beta))):
            raise ValueError("Coefficient JSON requires four finite alpha and beta values")
        atmosphere = dict(ionosphere=True, alpha=alpha, beta=beta)
        configs += [
            Experiment("ionosphere", **atmosphere),
            Experiment("atmosphere", troposphere=True, **atmosphere),
            Experiment("combined", mask_deg=10, weighting="elevation", outliers=True,
                       troposphere=True, **atmosphere),
        ]
    return configs


def write_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(obs: Path, nav: Path, output: Path, coefficients: dict | None,
        reference: dict[float, np.ndarray] | None = None, reference_description: str = "",
        coefficient_source: str = "", reference_source: str = "") -> None:
    approximate, _, epochs = parse_obs(obs)
    ephemerides = parse_nav(nav)
    configs = configurations(coefficients)
    if reference is not None and not any(epoch["time"] in reference for epoch in epochs):
        raise ValueError("Reference CSV has no timestamps matching the observation epochs")
    output.mkdir(parents=True, exist_ok=True)
    states = {name: np.r_[approximate, 0.0] for name in ["baseline"] + [c.name for c in configs]}
    results, residual_rows, summary = [], [], []

    for config in [None] + configs:
        name = "baseline" if config is None else config.name
        start = time.perf_counter()
        config_results, config_residuals = [], []
        for epoch in epochs:
            timestamp, measurements = epoch["time"], epoch["measurements"]
            if config is None:
                state, rms, pdop, count = solve_epoch(timestamp, measurements, ephemerides,
                                                       states[name], diagnostics={})
                details = []
                reason = "baseline_rejected" if state is None else ""
                if state is not None:
                    satellites = prepare_satellite_measurements(timestamp, measurements, ephemerides)
                    _, residuals = _linearize(satellites, state)
                    details = [{"prn": item[0], "azimuth_deg": math.nan,
                                "elevation_deg": math.nan, "weight": 1.0,
                                "residual_m": float(residual), "standardized_residual": math.nan}
                               for item, residual in zip(satellites, residuals)]
            else:
                state, pdop, details, count, reason = solve_experiment(
                    timestamp, measurements, ephemerides, states[name], config
                )
                rms = math.sqrt(float(np.mean([d["residual_m"]**2 for d in details]))) if details else math.nan
            if state is not None:
                states[name] = state
                if config is not None:
                    satellites = prepare_satellite_measurements(timestamp, measurements, ephemerides)
                    used_prns = {item["prn"] for item in details}
                    satellites = [item for item in satellites if item[0] in used_prns]
                hdop, vdop = horizontal_vertical_dop(satellites, state)
            else:
                hdop, vdop = math.nan, math.nan
            position = state[:3] if state is not None else np.full(3, np.nan)
            errors = np.full(3, np.nan)
            if state is not None and reference is not None and timestamp in reference:
                errors = reference_enu(position, reference[timestamp])
            config_results.append({
                "config": name, "time_gps_seconds": timestamp, "fixed": int(state is not None),
                "used": count, "x_m": position[0], "y_m": position[1], "z_m": position[2],
                "pdop": pdop, "hdop": hdop, "vdop": vdop, "residual_rms_m": rms, "status": reason,
                "east_error_m": errors[0], "north_error_m": errors[1], "up_error_m": errors[2],
            })
            config_residuals.extend({"config": name, "time_gps_seconds": timestamp, **item}
                                    for item in details)
        elapsed = time.perf_counter() - start
        results.extend(config_results)
        residual_rows.extend(config_residuals)
        fixed = [row for row in config_results if row["fixed"]]
        matched = [row for row in fixed if math.isfinite(row["east_error_m"])]
        all_residuals = np.array([row["residual_m"] for row in config_residuals])
        errors = np.array([[row["east_error_m"], row["north_error_m"], row["up_error_m"]]
                           for row in matched]).reshape(-1, 3)
        summary.append({
            "config": name, "epochs": len(epochs), "fixed_epochs": len(fixed),
            "fix_rate": len(fixed) / len(epochs), "reference_matches": len(matched),
            "four_satellite_fixes": sum(row["used"] == 4 for row in fixed),
            "outliers_removed": sum(len(row["status"].split(",")) for row in fixed if row["status"]),
            **reference_error_statistics(errors),
            "median_pdop": float(np.median([r["pdop"] for r in fixed])) if fixed else math.nan,
            "median_hdop": float(np.median([r["hdop"] for r in fixed])) if fixed else math.nan,
            "median_vdop": float(np.median([r["vdop"] for r in fixed])) if fixed else math.nan,
            "median_residual_rms_m": float(np.median([r["residual_rms_m"] for r in fixed])) if fixed else math.nan,
            "residual_mean_m": float(np.mean(all_residuals)) if len(all_residuals) else math.nan,
            "residual_std_m": float(np.std(all_residuals)) if len(all_residuals) else math.nan,
            "max_abs_residual_m": float(np.max(np.abs(all_residuals))) if len(all_residuals) else math.nan,
            "processing_seconds": elapsed,
        })
        if config_residuals:
            figure, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
            axes[0].hist(all_residuals, bins=40)
            axes[0].set(xlabel="Residual (m)", ylabel="Count", title=f"{name}: post-fit residuals")
            for prn in sorted({row["prn"] for row in config_residuals}):
                samples = [row for row in config_residuals if row["prn"] == prn]
                axes[1].plot([(row["time_gps_seconds"] - epochs[0]["time"]) / 60 for row in samples],
                             [row["residual_m"] for row in samples], ".", ms=2, label=prn)
            axes[1].set(xlabel="Elapsed GPS time (min)", ylabel="Residual (m)")
            axes[1].legend(ncol=3, fontsize="small")
            figure.savefig(output / f"residuals_{name}.png", dpi=120)
            plt.close(figure)

    write_rows(output / "epochs.csv", list(results[0]), results)
    write_rows(output / "residuals.csv",
               ["config", "time_gps_seconds", "prn", "azimuth_deg", "elevation_deg",
                "weight", "residual_m", "standardized_residual"], residual_rows)
    write_rows(output / "comparison.csv", list(summary[0]), summary)
    (output / "experiment_metadata.json").write_text(json.dumps({
        "observation_file": str(obs), "navigation_file": str(nav),
        "coefficients": coefficients, "reference_description": reference_description or None,
        "coefficient_source": coefficient_source or None, "reference_source": reference_source or None,
        "configurations": [asdict(config) for config in configs],
        "reference_matching": "exact GPS seconds; no interpolation",
        "troposphere_assumptions": "1013.25 hPa, 293.15 K, relative humidity 0.5; elevation floor 5 deg",
        "baseline": "original solve_epoch; no elevation mask",
        "limitations": "moving trajectory; median scatter is not accuracy; internal standardized residuals "
                       "require redundancy; assumptions are not measured weather",
    }, indent=2))
    print(f"Wrote {len(summary)} configurations for {len(epochs)} epochs to {output}")
    if coefficients is None:
        print("Klobuchar and combined configurations skipped: coefficients not supplied.")
    if reference is None:
        print("Reference accuracy omitted: no independent reference supplied.")
    elif not any(row["reference_matches"] for row in summary):
        print("Warning: reference timestamps matched, but no matching epoch had a position fix.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obs", type=project_path, default=ROOT / "data" / "trajectory_data_from_studyroom_to_dorm.obs")
    parser.add_argument("--nav", type=project_path, default=ROOT / "data" / "trajectory_data_from_studyroom_to_dorm.nav")
    parser.add_argument("--output", type=project_path, default=ROOT / "results" / "experiments")
    parser.add_argument("--coefficients", type=project_path, help="JSON with GPS alpha and beta arrays")
    parser.add_argument("--coefficients-source", default="", help="Provenance and validity time of GPS coefficients")
    parser.add_argument("--reference", type=project_path, help="Reference CSV, GPS seconds and ECEF metres")
    parser.add_argument("--reference-description", default="", help="Datum, time alignment and antenna details")
    args = parser.parse_args()
    if args.reference and not args.reference_description:
        parser.error("--reference requires --reference-description describing datum and antenna/time alignment")
    if args.coefficients and not args.coefficients_source:
        parser.error("--coefficients requires --coefficients-source describing provenance and validity time")
    coefficients = json.loads(args.coefficients.read_text()) if args.coefficients else None
    reference = read_reference(args.reference) if args.reference else None
    run(args.obs, args.nav, args.output, coefficients, reference, args.reference_description,
        args.coefficients_source, str(args.reference) if args.reference else "")


if __name__ == "__main__":
    main()
