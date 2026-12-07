# kalman-multi-target-tracker

A small, readable 2D multi-target tracking simulation in Python. Constant-velocity
targets move through a radar-like surveillance region; each scan returns noisy
Cartesian position detections, missed detections and uniformly scattered clutter.
Every track carries its own linear Kalman filter, measurements are assigned with
Mahalanobis gating and a global nearest-neighbour Hungarian assignment, and tracks
are confirmed and deleted with an M-of-N lifecycle. The demo plots truth,
measurements and confirmed tracks, and reports position/velocity RMSE and track
purity against ground truth.

![Truth, detections, clutter and confirmed tracks](docs/demo_tracks.png)

## Features

- **Constant-velocity Kalman filter** with the white-noise acceleration process
  model, Joseph-form covariance update and squared-Mahalanobis innovation distance.
- **Radar-like simulation**: independent target detection probability, Poisson
  clutter over a configurable region, unordered measurement lists and seeded
  reproducibility.
- **Global nearest-neighbour association**: chi-square gating per track followed by
  an optimal Hungarian assignment (`scipy.optimize.linear_sum_assignment`), applied
  confirmed-tracks-first so new tracks cannot steal established detections.
- **Track lifecycle**: birth from unassigned measurements, M-of-N confirmation
  (4 of 6 by default), coasting through misses and deletion after consecutive misses.
- **Scoring**: position and velocity RMSE, measurement-level track purity, false-track
  ratio and track-count history.
- **CLI demo** that writes a PNG figure and optional JSON metrics; headless
  (`Agg`) backend by default.
- **55 unit tests** covering the filter algebra, gating, assignment optimality,
  lifecycle rules, metrics and the CLI.

## How it works

### Motion and measurement model

A track state is `x = [p_x, p_y, v_x, v_y]^T`. With sampling interval `dt` and
acceleration noise density `q`, the constant-velocity model is

```
F = [[1, 0, dt, 0],        Q = q * [[dt^3/3, 0,      dt^2/2, 0     ],
     [0, 1, 0, dt],                  [0,      dt^3/3, 0,      dt^2/2],
     [0, 0, 1, 0 ],                  [dt^2/2, 0,      dt,     0     ],
     [0, 0, 0, 1 ]]                  [0,      dt^2/2, 0,      dt    ]]
```

and the sensor observes Cartesian position, `z = H x + v`, with
`H = [I_2  0_2]` and `v ~ N(0, R)`, `R = sigma^2 I_2`.

Prediction and update are the standard linear Kalman equations:

```
x^- = F x,          P^- = F P F^T + Q
nu  = z - H x^-,    S   = H P^- H^T + R
K   = P^- H^T S^-1
x   = x^- + K nu,   P = (I - K H) P^- (I - K H)^T + K R K^T
```

The Joseph form is used for `P` so it stays symmetric and positive semi-definite
in floating point.

### Gating and association

For each predicted track and measurement, the squared Mahalanobis distance is

```
d^2 = nu^T S^-1 nu  ~  chi2(2)
```

Under a correct Gaussian track, `d^2` follows a two-degree-of-freedom chi-square
distribution. A pair is admissible when `d^2 <= chi2.ppf(gate_prob, 2)` — 9.21 at
`gate_prob = 0.99`, giving a 99% elliptical gate. Admissible costs form a matrix
(with a large finite cost for rejected pairs); the Hungarian algorithm minimises
the **total** cost, which is why the result is a *global* nearest-neighbour
assignment rather than a per-track greedy choice.

The manager runs association twice per scan: confirmed tracks claim measurements
first, then tentative tracks compete for what remains. Measurements still
unclaimed at the end start new tentative tracks.

### Track lifecycle

A new track is seeded from one measurement, with unknown velocity (zero mean,
large variance). It is **tentative** and not reported until it satisfies
**M-of-N**: at least `M = 4` hits in the last `N = 6` scans (the birth
measurement counts as the first hit). A tentative track that fills the window
without reaching `M` is deleted. A confirmed track coasts through missed
detections and is deleted after `max_misses = 4` consecutive misses. Deleted
tracks are retained for scoring but never matched again.

### Metrics

- **Position RMSE** — per frame, confirmed estimates and true targets are first
  restricted to pairs within 50 m. The gated pairs are then matched so that the
  number of valid matches is maximised first and their total Euclidean distance
  is minimised second (a zero-cost dummy row/column lets a track or target stay
  unmatched). With squared errors `e_i^2` over matched pairs,

  `RMSE = sqrt(mean(e_i^2))`.

  The same matching yields velocity RMSE.
- **Track purity** — for a track with measurement source labels `s_j` (truth
  target index, or `-1` for clutter), purity is

  `max_k |{j : s_j = k, k >= 0}| / |{j}|`.

  Clutter stays in the denominator, so a track that follows false alarms scores
  near zero. The reported mean is weighted by track length. A confirmed track
  with purity below 0.5 counts as a false track.

## Project structure

```
kalman-multi-target-tracker/
├── src/kalman_mtt/
│   ├── filter.py       # CV Kalman filter, Joseph update, Mahalanobis distance
│   ├── simulation.py   # scenario presets, truth generation, detections + clutter
│   ├── association.py  # chi-square gating and Hungarian GNN assignment
│   ├── track.py        # Track, M-of-N lifecycle, TrackManager
│   ├── metrics.py      # RMSE, track purity, false-track ratio
│   ├── runner.py       # simulate → track → score pipeline
│   └── cli.py          # argparse demo and matplotlib figure
├── tests/              # pytest suite (filter, association, tracks, metrics, simulation, CLI)
├── docs/demo_tracks.png
├── .github/workflows/ci.yml
├── pyproject.toml
├── uv.lock
└── README.md
```

## Install and run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). No global installs.

```bash
uv sync                     # creates .venv and installs numpy, scipy, matplotlib
uv run kalman-mtt           # demo with defaults, writes docs/demo_tracks.png
uv run python -m kalman_mtt --help
```

Useful options:

```bash
uv run kalman-mtt --scenario dense --seed 3 --duration 40
uv run kalman-mtt --clutter 40 --pd 0.75 --meas-sigma 15
uv run kalman-mtt --output out/run.png --json out/metrics.json
```

`--scenario` is `crossing` (4 targets, two crossing) or `dense` (6 targets).
Tuning flags include `--process-var`, `--confirm-hits`, `--confirm-window` and
`--max-misses`.

## Tests

```bash
uv run pytest
```

## Sample output

Real output of `uv run kalman-mtt` (defaults, seed 7):

```
Kalman multi-target tracker - demo
--------------------------------------------
Scenario             crossing
Targets / frames     4 / 61
Duration / dt        60.0 s / 1.0 s
Measurement sigma    10.0 m
P_detect / clutter   0.85 / 20 per scan
Seed                 7
--------------------------------------------
Position RMSE        6.75 m
Velocity RMSE        1.09 m/s
Mean track purity    1.000
Confirmed tracks     3.75 (truth 4.00)
False track ratio    0.000
Confirmed track IDs  4
Matched positions    229
--------------------------------------------
Plot                 docs/demo_tracks.png
```

The confirmed count averages 3.75 because tracks need four hits before they are
reported, so the first three frames contain no confirmed tracks. With 4 of 6
confirmation, seed 7 produces exactly four track IDs and no false tracks; other
seeds at this clutter level occasionally add a short false track or re-acquire a
target after a fade.

## Limitations and future work

- Measurements are Cartesian with fixed covariance. A real radar reports
  range/bearing, which needs an EKF/UKF and range-dependent `R`.
- Targets follow an exact constant-velocity model. Manoeuvres would need a higher
  `q`, an IMM or a manoeuvre detector.
- GNN uses point estimates only. In dense clutter or during close crossings it can
  swap identities; JPDA or MHT would propagate ambiguity instead.
- Clutter is uniform and targets never occlude or enter/exist mid-scenario.
- The Hungarian step is `O(n^3)`; large scenes need sparse gating or clustering.
- Metrics rely on simulation source labels, which are unavailable on real data.
- Possible next steps: polar measurements with EKF, JPDA association, IMM motion
  models, GOSPA/OSPA metrics, track merging, and a YAML scenario format.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Cem C.
