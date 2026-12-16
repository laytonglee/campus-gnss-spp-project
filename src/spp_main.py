"""Command-line entry point for the campus GPS SPP analysis."""

import argparse
from pathlib import Path

from analysis import run_analysis


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPS C1C broadcast-ephemeris SPP.")
    parser.add_argument(
        "--obs", type=Path,
        default=PROJECT_ROOT / "data" / "trajectory_data_from_studyroom_to_dorm.obs",
    )
    parser.add_argument(
        "--nav", type=Path,
        default=PROJECT_ROOT / "data" / "trajectory_data_from_studyroom_to_dorm.nav",
    )
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args()
    run_analysis(args.obs, args.nav, args.output)


if __name__ == "__main__":
    main()
