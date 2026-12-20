# Campus GNSS SPP — Project Guide

This project processes a campus walk recorded from the study room to the dorm
and estimates a receiver trajectory with a standalone GPS single-point
positioning (SPP) implementation. It includes the original u-blox recording,
RINEX 3 observation/navigation files, modular Python source, four instructional
notebooks, and generated result files.

The supplied observation log has 1,117 epochs from 17:05:16.999 to
17:25:33.991 GPS time, or about 20.28 minutes, with some gaps. This exceeds the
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
│   ├── ubx_clock_diagnostics.py
│   └── spp_main.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_spp_testing.ipynb
│   ├── 03_accuracy_analysis.ipynb
│   └── 04_gps_spp_methodology_and_analysis.ipynb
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
| `ubx_clock_diagnostics.py` | Inspect raw receiver clock-reset flags and adjacent GPS code changes |
| `spp_main.py` | Command-line entry point and default input/output locations |

The source directory is added to Python's import path by running the CLI file
directly or by the first three notebooks. The fourth notebook contains a
self-contained snapshot of the baseline and experiment implementations; changes
to `src` must be synchronized into it separately.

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

## Controlled experiments

The original pipeline above remains the baseline. Run the separate experiment
runner without overwriting its outputs:

```powershell
uv run --no-sync python src\run_experiments.py
```

By default this writes to `results\experiments`. It compares the original
solver with 0, 5, 10, 15, 20 and 30 degree masks; elevation-weighted least
squares (`sin(elevation)^2`); internally standardized residual screening; and
a Saastamoinen-style tropospheric correction. The troposphere model uses
assumed surface conditions of 1013.25 hPa, 293.15 K and 50% relative humidity,
and a simple secant mapping with a 5 degree elevation floor. These are not
measured weather and the simple mapping is unreliable at low elevations.
The experimental 0 degree mask differs from the original baseline, which has
no elevation mask. PDOP remains the unweighted geometric PDOP.

The updated NAV header includes GPSA/GPSB ionospheric coefficients. A copy
is provided in `data\klobuchar_coefficients.json` for the experiment runner.
The header does not independently establish their validity interval; verify
their provenance and applicability to the observation period. If the NAV
file changes, check the JSON against its GPSA/GPSB records before reuse.
To include the Klobuchar-only, combined atmospheric and combined-model
configurations:

```powershell
uv run --no-sync python src\run_experiments.py --coefficients data\klobuchar_coefficients.json --coefficients-source "GPSA/GPSB in supplied RINEX NAV header; validity interval not independently verified" --output results\experiments-with-iono
```

For moving-trajectory accuracy, provide an independent reference CSV with
columns `time_gps_seconds,x_m,y_m,z_m`. Time is seconds since the GPS epoch
1980-01-06 in GPS time, and positions are ECEF metres in the same frame and
antenna reference point as the SPP solution. Matching is **exact**; there is
no interpolation, time-system conversion or antenna offset correction.
Prepare and verify synchronization, datum and antenna offsets beforehand:

```powershell
uv run --no-sync python src\run_experiments.py --reference data\reference.csv --reference-description "frame, antenna and time-alignment provenance"
```

No reference is supplied, so reference accuracy metrics are unavailable by default. A static
control point is not a valid reference for the entire moving route.
`epochs.csv` records per-epoch solutions, reference errors and status;
`residuals.csv` contains post-fit residuals per satellite; `comparison.csv`
contains fix rates, four-satellite counts, residual statistics, PDOP, HDOP,
VDOP, elapsed processing times and, when matched, ENU/horizontal/3D RMSE and
mean errors plus ENU error standard deviations. ENU mean errors are signed;
horizontal and 3D mean errors are mean distances. ENU error standard deviation
uses the sample definition and requires at least two matched fixes. The residual
figures show distributions and per-satellite time series. Input assumptions
and configurations are recorded in `experiment_metadata.json`.
Processing times include the runner's diagnostic work and are not benchmark
measurements. Reference metrics use only matching fixed epochs; compare
configurations on a common matched epoch set before drawing accuracy claims.
The baseline `spp_results.csv` also includes HDOP and VDOP per fixed epoch.
These DOP values are unweighted geometric measures in the WGS-84 geodetic
local frame, including for weighted experiments; they are not accuracy errors.

The outlier experiment uses a threshold of 3 on internally standardized
weighted post-fit residuals, removing one observation at a time only when
redundancy remains. This statistic is bounded by the square root of the
residual degrees of freedom; with this dataset's at most six usable GPS
satellites it cannot exceed 3, so this experiment cannot identify outliers
here. Four-satellite fixes have no residual redundancy. Small residuals,
median-centered trajectory scatter, and agreement with another solver are
not independent accuracy measurements. The optional variance-based weighting
model remains unimplemented because no measurement variance model has been
established.

The Klobuchar implementation follows the
[Navipedia algorithm](https://gssc.esa.int/navipedia/index.php/Klobuchar_Ionospheric_Model).
Both atmospheric models are approximations, and neither an improvement nor a
best elevation mask can be established without a suitable reference.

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
4. **`04_gps_spp_methodology_and_analysis.ipynb`** traces the baseline and runs the atmospheric,
   weighting, elevation-mask and residual experiments in memory. It includes a
   skyplot and per-satellite atmospheric delay diagnostics, checks the
   coefficient JSON against the NAV header and optionally evaluates an
   independent reference trajectory. The evaluation section reports HDOP and
   VDOP and adds reference-based mean errors and standard deviations when a
   reference is supplied. Functions and analysis steps have separate titled
   cells with explanations and relevant equations; run the cells in order.

The notebooks find the project root whether the working directory is the
repository root or `notebooks/`. Keep `data/` and `src/` at their documented
locations.

## Positioning algorithm

The implementation is GPS-only and uses the `C1C` pseudorange field:

1. The RINEX reader obtains GPS C1C observations and the approximate receiver
   ECEF coordinate from the observation header. It parses GPS broadcast
   ephemerides from the NAV file.
2. For each observed GPS satellite, the nearest healthy ephemeris within its
   broadcast fit interval is selected using its GPS week and reference time.
   The fit interval is centered on the reference time; if omitted or zero, a
   four-hour total interval is assumed. Missing health/week, unhealthy
   satellites and out-of-fit records are excluded and counted in the summary.
   This is post-processing and can use a record transmitted after an epoch.
3. Newton-Raphson iteration solves Kepler's equation with a convergence
   tolerance and explicit failure on invalid inputs or non-convergence. The
   broadcast orbit includes harmonic corrections and inclination/node
   evolution. Satellite clock bias includes the broadcast polynomial and
   relativistic correction.
4. The satellite state is evaluated at estimated signal transmit time with
   satellite clock correction. The first-order Sagnac correction accounts for
   Earth rotation using geometric range rather than the receiver-clock-biased
   pseudorange.
5. Iterative least squares estimates receiver `[X, Y, Z]` and receiver clock
   bias in metres from the pseudorange model:

   ```text
   P_i = geometric_range_i + Sagnac_i + receiver_clock_bias_m
        - c * satellite_clock_bias_s
   ```

6. The solver requires at least four usable satellites and rejects
   non-converged, singular or ill-conditioned geometry. It recomputes
   post-fit residuals and PDOP at the returned position. Epochs without a
   solution are unavailable, not carried forward as fabricated positions.
   With exactly four satellites, the four estimated unknowns leave no residual
   redundancy, so a small residual does not establish accuracy.
7. ECEF positions are converted to local ENU offsets relative to the median
   solution position for trajectory plots and repeatability statistics.

No atmospheric correction is applied in the current solution. The observation
file includes mixed-constellation measurements, but the supplied navigation
file contains only six GPS broadcast PRNs, so this implementation deliberately
does not mix measurements across constellation time systems or datums.
The RINEX reader is designed for this dataset, not all RINEX files: it reads
GPS C1C, handles observation-type header continuations, accepts ordinary
observation epochs and power-failure flags 0 and 1, and rejects other event
flags and detected multiline satellite observation records. The navigation
reader supports GPS broadcast ephemerides. A missing observation time-system
header is treated as GPS; a declared non-GPS time system is rejected.

## Output files

The pipeline writes these files into `results/`:

| Output | Contents |
|---|---|
| `spp_results.csv` | Per-epoch GPS time (`time_gps`), GPS measurement counts, ECEF solution, receiver clock bias, residual RMS, PDOP, fixed flag, epoch gap, clock step and median common-satellite code step |
| `enu_errors_m.csv` | East, north, and up offsets relative to the median SPP position |
| `position_statistics.csv` | Duration, valid fixes, ENU standard deviations, median PDOP, and median residual RMS |
| `analysis_summary.txt` | Human-readable experiment summary |
| `trajectory.png` | Median-centered horizontal E/N trajectory |
| `enu_vs_time.png` | East, north, and up offsets against elapsed time |
| `pdop.png` | PDOP against elapsed time |
| `residuals.png` | Post-fit residual RMS against elapsed time |
| `receiver_clock.png` | Estimated receiver clock bias in milliseconds against elapsed time |
| `trajectory_analysis.png` | Combined trajectory, ENU, PDOP, and residual overview |

Time-series plots use elapsed minutes from the first observation, rather than
assuming every recorded epoch is one second apart. Epochs without a position
fix appear as gaps. ENU offsets are relative to the median solution, not a
surveyed reference.

## Results and interpretation

Run the solver or accuracy notebook to obtain current statistics. Earlier
outputs were produced before timestamp and solver corrections and should not
be used to evaluate the updated solution. The CSV's `time_gps` field is GPS
time, not UTC; no GPS-to-UTC leap-second conversion is applied. The supplied
observation header does not state whether receiver-clock offsets were applied;
the solver estimates a receiver clock bias per epoch rather than inventing a
clock correction.

The corrected run on the supplied data found a largest adjacent receiver-clock
step of approximately -10,792,420 m in 0.964 s. The median simultaneous change
in common GPS pseudoranges was approximately -10,792,284 m. The original
u-blox RXM-RAWX record at GPS week 2449, time of week 234482.002 s, reports
the receiver clock-reset-applied status bit. The preceding receiver TOW is
234481.038 s. For G05, raw code changes from 32,814,314.853 m to
22,022,030.499 m, or -10,792,284.354 m. This corroborates a reported receiver
clock reset and a common-mode measurement change; it does not establish why
the receiver reset its clock. Inspect the raw evidence with:

```powershell
uv run --no-sync python src\ubx_clock_diagnostics.py --week 2449 --tow 234482.002 --window 5
```

The diagnostic checks UBX checksums, warns about corrupt/truncated frames,
and uses valid GPS L1 pseudoranges shared by consecutive RAWX epochs. One
invalid or truncated UBX frame was reported for this recording. The status
bit is defined by the [RXM-RAWX message documentation](https://docs.ros.org/en/noetic/api/ublox_msgs/html/msg/RxmRAWX.html).
Raw epoch gaps and per-epoch clock/code steps are retained in the CSV for
investigation. The run excluded 441 satellite observations outside the
fit interval and 1,332 observations without matching GPS ephemerides. It
contained 27 four-satellite epochs with no residual degrees of freedom.

These are repeatability/scatter statistics around the median solution, not
accuracy relative to surveyed ground truth. The unexpectedly large scatter
should be discussed as an experiment result rather than hidden by smoothing.
The observation route is on a campus and can include buildings, trees,
reflections, and indoor/outdoor transitions. Multipath, blocked signals,
non-line-of-sight measurements, stale/incomplete ephemerides, and low
measurement redundancy can all bias a pseudorange solution. PDOP describes
satellite geometry only; it cannot detect multipath or other measurement
biases, so PDOP and residual RMS should be interpreted together.

### Independent mathematical and RTKLIB checks

Orbit propagation is checked against an independently integrated synthetic
two-body orbit and a separate bisection/matrix formulation for the recorded
G05 ephemeris. Tests also cover Kepler convergence, clock correction and
week wrap, transmit time, known-position recovery, singular geometry, PDOP,
and final residuals. The broadcast orbit and clock formulations can be
cross-checked with ESA Navipedia's
[satellite coordinates](https://gssc.esa.int/navipedia/index.php/GPS_and_Galileo_Satellite_Coordinates_Computation)
and [clock modelling](https://gssc.esa.int/navipedia/index.php/Clock_Modelling)
descriptions.

An optional comparison uses PyRTKLIB 0.2.7 as an independent implementation.
For available satellites at the first, middle and last epochs, GPS broadcast
positions agree within 1 mm and clock corrections within 1 ps when supplied
the same parsed ephemeris. The complete position comparison separately lets
RTKLIB read the RINEX files and uses GPS, broadcast ephemerides, a zero-degree
elevation mask and no ionosphere or troposphere model. Among 1,117 epochs,
1,116 had successful solutions with identical used GPS satellite sets; one
used a different set and was excluded from the distance statistics:

| 3D difference between SPP and RTKLIB positions | Metres |
|---|---:|
| First epoch | 2.607 |
| Minimum | 1.524 |
| Median | 2.198 |
| 95th percentile | 6.107 |
| Maximum | 14.091 |

These are **differences between implementations, not positioning errors
against ground truth**. Their measurement processing and weighting are not
identical; the contribution of individual model differences has not been
isolated. Comparison with surveyed coordinates or precise products remains
necessary to assess absolute accuracy.

Run the independent tests without adding PyRTKLIB to the project dependencies:

```powershell
uv run --no-sync --with pyrtklib==0.2.7 python -m unittest discover -s tests -p "test_rtklib_reference.py" -v
```

This requires a compatible PyRTKLIB wheel and access to the package or uv's
cache. The standard test command below skips these optional comparisons when
PyRTKLIB is unavailable.

Potential improvements include recording complete same-session navigation
data for all observed constellations, implementing constellation-specific
time/clock models, adding elevation/CN0-dependent weighting and robust
outlier rejection, applying suitable ionospheric/tropospheric models, and
comparing against surveyed or differential-GNSS reference coordinates.

Run the focused automated tests with:

```powershell
uv run --no-sync python -m unittest discover -s tests -p "test_*.py" -v
```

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
