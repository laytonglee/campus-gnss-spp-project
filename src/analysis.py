"""Batch SPP execution, output tables, summary statistics, and plots."""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from least_squares import ecef_to_enu, horizontal_vertical_dop, solve_epoch
from pseudorange import prepare_satellite_measurements
from rinex_reader import parse_nav, parse_obs
from constants import C


def create_analysis_figures(
    elapsed_minutes: np.ndarray,
    enu: np.ndarray,
    pdop: np.ndarray,
    residual_rms: np.ndarray,
    clock_bias: np.ndarray | None = None,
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

    figures = {
        "trajectory_analysis.png": overview,
        "trajectory.png": trajectory,
        "enu_vs_time.png": components,
        "pdop.png": pdop_fig,
        "residuals.png": residual_fig,
    }
    if clock_bias is not None:
        clock_fig, clock_ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
        clock_ax.plot(elapsed_minutes, clock_bias / C * 1e3)
        clock_ax.set(xlabel="Elapsed time (min)", ylabel="Receiver clock bias (ms)",
                     title="Estimated receiver clock bias")
        clock_ax.grid(True, alpha=0.3)
        figures["receiver_clock.png"] = clock_fig
    return figures


def add_clock_diagnostics(rows: list[dict[str, object]], epochs: list[dict[str, object]]) -> str:
    """Compare consecutive clock changes with raw common-satellite code changes."""
    for index, row in enumerate(rows):
        row["epoch_gap_s"] = math.nan
        row["clock_step_m"] = math.nan
        row["common_code_step_m"] = math.nan
        if index == 0:
            continue
        row["epoch_gap_s"] = epochs[index]["time"] - epochs[index - 1]["time"]
        if not row["fixed"] or not rows[index - 1]["fixed"]:
            continue
        row["clock_step_m"] = row["clock_bias_m"] - rows[index - 1]["clock_bias_m"]
        previous = epochs[index - 1]["measurements"]
        current = epochs[index]["measurements"]
        common = previous.keys() & current.keys()
        if common:
            row["common_code_step_m"] = float(np.median([current[prn] - previous[prn] for prn in common]))
    steps = [row for row in rows if np.isfinite(row["clock_step_m"])]
    if not steps:
        return "Clock changes: no consecutive valid fixes available\n"
    largest = max(steps, key=lambda row: abs(row["clock_step_m"]))
    return (
        f"Largest adjacent receiver clock change: {largest['clock_step_m']:.3f} m "
        f"at {largest['time_gps']} GPS; elapsed {largest['epoch_gap_s']:.3f} s; "
        f"median common GPS code change {largest['common_code_step_m']:.3f} m\n"
    )


def run_analysis(obs_path: Path, nav_path: Path, output_dir: Path) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    approximate_xyz, _, epochs = parse_obs(obs_path)
    ephemerides = parse_nav(nav_path)
    state = np.r_[approximate_xyz, 0.0]
    rows = []
    solution_rejections: dict[str, int] = {}
    ephemeris_rejections: dict[str, int] = {}
    for epoch in epochs:
        solution, residual_rms, pdop, used = solve_epoch(
            epoch["time"], epoch["measurements"], ephemerides, state,
            solution_rejections, ephemeris_rejections,
        )
        if solution is None:
            position = [math.nan, math.nan, math.nan, math.nan]
            hdop, vdop = math.nan, math.nan
        else:
            state = solution
            position = solution.tolist()
            satellites = prepare_satellite_measurements(epoch["time"], epoch["measurements"], ephemerides)
            hdop, vdop = horizontal_vertical_dop(satellites, solution)
        rows.append({
            "time_gps": epoch["datetime"].replace(tzinfo=None).isoformat(),
            "gps_observations": len(epoch["measurements"]),
            "used": used,
            "x_m": position[0],
            "y_m": position[1],
            "z_m": position[2],
            "clock_bias_m": position[3],
            "residual_rms_m": residual_rms,
            "pdop": pdop,
            "hdop": hdop,
            "vdop": vdop,
            "fixed": int(solution is not None),
        })

    clock_summary = add_clock_diagnostics(rows, epochs)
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
    fixed_hdop = np.array([row["hdop"] for row in fixed_rows])
    fixed_vdop = np.array([row["vdop"] for row in fixed_rows])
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
        f"HDOP median: {np.median(fixed_hdop):.2f}; VDOP median: {np.median(fixed_vdop):.2f}\n"
        f"Residual RMS median (m): {np.median(fixed_rms):.3f}\n"
        f"Rejected epochs by reason: {solution_rejections or 'none'}\n"
        f"Excluded satellite observations by ephemeris reason: {ephemeris_rejections or 'none'}\n"
        f"{clock_summary}"
    )
    (output_dir / "analysis_summary.txt").write_text(summary)

    elapsed_minutes = np.array([(epoch["time"] - epochs[0]["time"]) / 60 for epoch in epochs])
    enu_by_epoch = np.full((len(rows), 3), np.nan)
    enu_by_epoch[np.array([bool(row["fixed"]) for row in rows])] = enu
    figures = create_analysis_figures(
        elapsed_minutes, enu_by_epoch,
        np.array([row["pdop"] for row in rows]),
        np.array([row["residual_rms_m"] for row in rows]),
        np.array([row["clock_bias_m"] for row in rows]),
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
            ["median_hdop", np.median(fixed_hdop)],
            ["median_vdop", np.median(fixed_vdop)],
            ["median_residual_rms_m", np.median(fixed_rms)],
        ])
    print(summary)
    return rows
