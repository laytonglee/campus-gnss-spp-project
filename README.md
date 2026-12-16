# Campus GNSS SPP — Project Guide

This project processes a campus walk recorded from the study room to the dorm
and estimates a receiver trajectory with a standalone GPS single-point
positioning (SPP) implementation. It includes the original u-blox recording,
RINEX 3 observation/navigation files, modular Python source, three instructional
notebooks, and generated result files.

The supplied observation log has 1,117 approximately one-second epochs from
17:05:16.999 to 17:25:33.991 UTC, or about 20 minutes. This exceeds the
assignment's ten-minute collection requirement.

## Project structure

```text
.
├── data/
│   ├── trajectory_data_from_studyroom_to_dorm.ubx  # original receiver log
│   ├── trajectory_data_from_studyroom_to_dorm.obs  # RINEX observations
│   └── trajectory_data_from_studyroom_to_dorm.nav  # RINEX navigation
├── src/
│   ├── constants.py
│   ├── rinex_reader.py
│   ├── satellite_position.py
│   ├── satellite_clock.py
│   ├── pseudorange.py
│   ├── least_squares.py
│   ├── analysis.py
│   └── spp_main.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_spp_testing.ipynb
│   └── 03_accuracy_analysis.ipynb
├── results/             # generated CSV files, summaries, and plots
├── pyproject.toml       # project metadata and dependency constraints
├── uv.lock              # resolved dependency lockfile
└── .gitignore
```

### Source modules

| Module | Responsibility |
|---|---|
| `constants.py` | Speed of light and GPS orbital constants |
| `rinex_reader.py` | RINEX 3 GPS C1C observations and GPS navigation parsing |
| `satellite_position.py` | Broadcast ephemeris selection, Kepler solution, and ECEF satellite position |
| `satellite_clock.py` | Broadcast satellite clock and relativistic correction |
| `pseudorange.py` | Transmit-time satellite states and Earth-rotation correction |
| `least_squares.py` | Receiver ECEF/clock estimation, PDOP, residual RMS, and ECEF-to-ENU |
| `analysis.py` | Batch processing, output tables, summary statistics, and figures |
| `spp_main.py` | Command-line entry point and default input/output locations |

The source directory is added to Python's import path by running the CLI file
directly or by the notebooks. The notebooks import these same modules rather
than maintaining a second implementation of the positioning algorithm.

## Environment setup with uv

Use the project-local `.venv`; do not install these project dependencies into a
shared/global Python environment. The required Python version is 3.11 or newer.
`pyproject.toml` declares the dependencies, and `uv.lock` records their
resolved versions.

From the project root in PowerShell:

```powershell
uv sync
```

`uv sync` creates or synchronizes `.venv` from the lockfile. In VS Code, select
the interpreter:

```text
.venv\Scripts\python.exe
```

Register a Jupyter kernel inside this project environment (no user-wide kernel
installation is needed):

```powershell
uv run python -m ipykernel install --prefix .venv --name campus-gnss-spp --display-name "Python (campus-gnss-spp)"
```

Then select **Python (campus-gnss-spp)** as the kernel for the notebooks.

> **Current workspace note:** the `.venv` in this workspace was initially
> created with access to preinstalled system packages because PyPI wheel
> downloads were exceptionally slow. The notebook and CLI were validated with
> that project-local interpreter. To force a clean, isolated environment when
> downloads are practical, recreate only the project `.venv` and sync again:
>
> ```powershell
> uv venv --clear --python 3.11
> uv sync
> uv run python -m ipykernel install --prefix .venv --name campus-gnss-spp --display-name "Python (campus-gnss-spp)"
> ```

## Running the solver

Once the environment is synced, run the command-line SPP pipeline from the
project root:

```powershell
uv run python src\spp_main.py
```

In the current workspace before a complete package sync, use `--no-sync` to
run using the existing local interpreter and its already available packages:

```powershell
uv run --no-sync python src\spp_main.py
```

By default, the program reads the OBS and NAV files from `data/` and writes
results to `results/`. Paths can be overridden:

```powershell
uv run python src\spp_main.py --obs data\trajectory_data_from_studyroom_to_dorm.obs --nav data\trajectory_data_from_studyroom_to_dorm.nav --output results
```

The raw UBX file is retained as the original recording; the Python SPP pipeline
uses the RINEX OBS/NAV pair.

## Notebook workflow

Open the notebooks from VS Code and execute them from top to bottom:

1. **`01_data_exploration.ipynb`** parses the observation/navigation files,
   verifies the recording duration, and examines GPS pseudorange availability
   and navigation PRNs.
2. **`02_spp_testing.ipynb`** exercises one real epoch through the satellite
   orbit, clock, measurement preparation, and least-squares functions. It
   checks finite state outputs and sufficient satellites, not that the
   environment produces survey-grade accuracy.
3. **`03_accuracy_analysis.ipynb`** solves all epochs, computes ENU scatter,
   summarizes PDOP/residuals, plots the trajectory and quality measures, and
   writes the analysis outputs.

The notebooks find the project root whether the working directory is the
repository root or `notebooks/`. Keep `data/` and `src/` at their documented
locations.

## Positioning algorithm

The implementation is GPS-only and uses the `C1C` pseudorange field:

1. The RINEX reader obtains GPS C1C observations and the approximate receiver
   ECEF coordinate from the observation header. It parses GPS broadcast
   ephemerides from the NAV file.
2. For each observed GPS satellite, the nearest available ephemeris is selected
   by wrapped GPS time. Satellites without a corresponding navigation record
   are skipped.
3. The broadcast Kepler orbit is propagated with the harmonic corrections and
   inclination/node evolution. Satellite clock bias includes the broadcast
   polynomial and relativistic correction.
4. The satellite state is evaluated at estimated signal transmit time. Earth
   rotation during signal travel is applied to satellite ECEF coordinates.
5. Iterative least squares estimates receiver `[X, Y, Z]` and receiver clock
   bias in metres from the pseudorange model:

   ```text
   P_i = geometric_range_i + receiver_clock_bias_m
        - c * satellite_clock_bias_s
   ```

6. The solver requires at least four usable satellites. It reports a solution,
   number of satellites used, post-fit pseudorange residual RMS, and PDOP for
   each valid epoch. Epochs without a solution are represented as unavailable,
   not carried forward as a fabricated position.
7. ECEF positions are converted to local ENU offsets relative to the median
   solution position for trajectory plots and repeatability statistics.

No atmospheric correction is applied in the current solution. The observation
file includes mixed-constellation measurements, but the supplied navigation
file contains only six GPS broadcast PRNs, so this implementation deliberately
does not mix measurements across constellation time systems or datums.

## Output files

The pipeline writes these files into `results/`:

| Output | Contents |
|---|---|
| `spp_results.csv` | Per-epoch UTC time, GPS measurement counts, ECEF solution, receiver clock bias, residual RMS, PDOP, and fixed flag |
| `enu_errors_m.csv` | East, north, and up offsets relative to the median SPP position |
| `position_statistics.csv` | Duration, valid fixes, ENU standard deviations, median PDOP, and median residual RMS |
| `analysis_summary.txt` | Human-readable experiment summary |
| `trajectory.png` | Median-centered horizontal E/N trajectory |
| `enu_vs_time.png` | East, north, and up offsets against elapsed time |
| `pdop.png` | PDOP against elapsed time |
| `residuals.png` | Post-fit residual RMS against elapsed time |
| `trajectory_analysis.png` | Combined trajectory, ENU, PDOP, and residual overview |

Time-series plots use elapsed minutes from the first observation, rather than
assuming every recorded epoch is one second apart. Epochs without a position
fix appear as gaps. ENU offsets are relative to the median solution, not a
surveyed reference.

## Results and interpretation

Run the solver or accuracy notebook to obtain current statistics. Earlier
outputs were produced before the observation timestamp parser was corrected
and should not be used to evaluate the solution.

These are repeatability/scatter statistics around the median solution, not
accuracy relative to surveyed ground truth. The unexpectedly large scatter
should be discussed as an experiment result rather than hidden by smoothing.
The observation route is on a campus and can include buildings, trees,
reflections, and indoor/outdoor transitions. Multipath, blocked signals,
non-line-of-sight measurements, stale/incomplete ephemerides, and low
measurement redundancy can all bias a pseudorange solution. PDOP describes
satellite geometry only; it cannot detect multipath or other measurement
biases, so PDOP and residual RMS should be interpreted together.

Potential improvements include recording complete same-session navigation
data for all observed constellations, implementing constellation-specific
time/clock models, adding elevation/CN0-dependent weighting and robust
outlier rejection, applying suitable ionospheric/tropospheric models, and
comparing against surveyed or differential-GNSS reference coordinates.

## Troubleshooting

- **Missing OBS/NAV file:** run from the project root and confirm the files are
  under `data/`; otherwise pass explicit `--obs` and `--nav` paths.
- **Missing Python module:** select `.venv\Scripts\python.exe` in VS Code and
  run `uv sync`. The current workspace may require `uv run --no-sync` until
  dependency downloads complete.
- **Notebook kernel unavailable:** register it with the `ipykernel install`
  command above, then select `Python (campus-gnss-spp)` in the notebook.
- **Few or no valid fixes:** check that the NAV file contains matching GPS
  ephemerides and that each epoch has at least four usable GPS C1C
  pseudoranges. The solver intentionally does not create positions for
  unavailable epochs.
