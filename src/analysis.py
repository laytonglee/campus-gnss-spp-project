"""Batch SPP execution, output tables, summary statistics, and plots."""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from least_squares import ecef_to_enu, solve_epoch
from rinex_reader import parse_nav, parse_obs


def create_analysis_figures(
    elapsed_minutes: np.ndarray,
    enu: np.ndarray,
    pdop: np.ndarray,
    residual_rms: np.ndarray,
) -> dict[str, plt.Figure]:
    """Create trajectory and quality plots aligned to observation time."""
    overview, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes[0, 0].plot(enu[:, 0], enu[:, 1], ".", ms=2)
    axes[0, 0].set(xlabel="East (m)", ylabel="North (m)", title="Median-centered ENU trajectory")
    axes[0, 0].axis("equal")
    for component, label in enumerate(("East", "North", "Up")):
        axes[0, 1].plot(elapsed_minutes, enu[:, component], label=label)
    axes[0, 1].set(xlabel="Elapsed time (min)", ylabel="Offset (m)", title="ENU components")
    axes[0, 1].legend()
    axes[1, 0].plot(elapsed_minutes, pdop)
    axes[1, 0].set(xlabel="Elapsed time (min)", ylabel="PDOP", title="Satellite geometry")
    axes[1, 1].plot(elapsed_minutes, residual_rms)
    axes[1, 1].set(xlabel="Elapsed time (min)", ylabel="Residual RMS (m)", title="Post-fit residual")

    trajectory, trajectory_ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    trajectory_ax.plot(enu[:, 0], enu[:, 1], ".", ms=2)
    trajectory_ax.set(xlabel="East (m)", ylabel="North (m)", title="Median-centered SPP trajectory")
    trajectory_ax.axis("equal")

    components, component_axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    for component, (axis, label) in enumerate(zip(component_axes, ("East", "North", "Up"))):
        axis.plot(elapsed_minutes, enu[:, component])
        axis.set(ylabel=f"{label} (m)")
        axis.grid(True, alpha=0.3)
    component_axes[0].set_title("Median-centered ENU components")
    component_axes[-1].set_xlabel("Elapsed time (min)")

    pdop_fig, pdop_ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    pdop_ax.plot(elapsed_minutes, pdop)
    pdop_ax.set(xlabel="Elapsed time (min)", ylabel="PDOP", title="Position dilution of precision")
    pdop_ax.grid(True, alpha=0.3)

    residual_fig, residual_ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    residual_ax.plot(elapsed_minutes, residual_rms)
    residual_ax.set(xlabel="Elapsed time (min)", ylabel="Residual RMS (m)", title="Post-fit pseudorange residual")
    residual_ax.grid(True, alpha=0.3)

    return {
        "trajectory_analysis.png": overview,
        "trajectory.png": trajectory,
        "enu_vs_time.png": components,
        "pdop.png": pdop_fig,
        "residuals.png": residual_fig,
    }


def run_analysis(obs_path: Path, nav_path: Path, output_dir: Path) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    approximate_xyz, _, epochs = parse_obs(obs_path)
    ephemerides = parse_nav(nav_path)
    state = np.r_[approximate_xyz, 0.0]
    rows = []
    for epoch in epochs:
        solution, residual_rms, pdop, used = solve_epoch(
            epoch["time"], epoch["measurements"], ephemerides, state
        )
        if solution is None:
            position = [math.nan, math.nan, math.nan, math.nan]
        else:
            state = solution
            position = solution.tolist()
        rows.append({
            "time_utc": epoch["datetime"].isoformat(),
            "gps_observations": len(epoch["measurements"]),
            "used": used,
            "x_m": position[0],
            "y_m": position[1],
            "z_m": position[2],
            "clock_bias_m": position[3],
            "residual_rms_m": residual_rms,
            "pdop": pdop,
            "fixed": int(solution is not None),
        })

    with (output_dir / "spp_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fixed_rows = [row for row in rows if row["fixed"]]
    if not fixed_rows:
        raise RuntimeError("No valid SPP epochs: fewer than four GPS satellites with ephemerides.")
    xyz = np.array([[row["x_m"], row["y_m"], row["z_m"]] for row in fixed_rows])
    reference = np.median(xyz, axis=0)
    enu = np.array([ecef_to_enu(position - reference, reference) for position in xyz])
    np.savetxt(output_dir / "enu_errors_m.csv", enu, delimiter=",",
               header="east_m,north_m,up_m", comments="")
    standard_deviation = np.std(enu, axis=0, ddof=1) if len(enu) > 1 else np.full(3, math.nan)
    fixed_pdop = np.array([row["pdop"] for row in fixed_rows])
    fixed_rms = np.array([row["residual_rms_m"] for row in fixed_rows])
    duration_min = (epochs[-1]["time"] - epochs[0]["time"]) / 60
    summary = (
        f"Observation duration: {duration_min:.2f} min\n"
        f"Total epochs: {len(epochs)}\n"
        f"Fixed epochs: {len(fixed_rows)} ({100 * len(fixed_rows) / len(rows):.1f}%)\n"
        f"GPS navigation PRNs: {', '.join(sorted(ephemerides))}\n"
        f"Median-centered ENU standard deviation (m): "
        f"E={standard_deviation[0]:.3f}, N={standard_deviation[1]:.3f}, U={standard_deviation[2]:.3f}\n"
        f"PDOP median/min/max: {np.median(fixed_pdop):.2f}/"
        f"{np.min(fixed_pdop):.2f}/{np.max(fixed_pdop):.2f}\n"
        f"Residual RMS median (m): {np.median(fixed_rms):.3f}\n"
    )
    (output_dir / "analysis_summary.txt").write_text(summary)

    elapsed_minutes = np.array([(epoch["time"] - epochs[0]["time"]) / 60 for epoch in epochs])
    enu_by_epoch = np.full((len(rows), 3), np.nan)
    enu_by_epoch[np.array([bool(row["fixed"]) for row in rows])] = enu
    figures = create_analysis_figures(
        elapsed_minutes, enu_by_epoch,
        np.array([row["pdop"] for row in rows]),
        np.array([row["residual_rms_m"] for row in rows]),
    )
    for filename, figure in figures.items():
        figure.savefig(output_dir / filename, dpi=160)
        plt.close(figure)

    with (output_dir / "position_statistics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows([
            ["duration_min", duration_min],
            ["epochs", len(rows)],
            ["fixed_epochs", len(fixed_rows)],
            ["east_std_m", standard_deviation[0]],
            ["north_std_m", standard_deviation[1]],
            ["up_std_m", standard_deviation[2]],
            ["median_pdop", np.median(fixed_pdop)],
            ["median_residual_rms_m", np.median(fixed_rms)],
        ])
    print(summary)
    return rows
