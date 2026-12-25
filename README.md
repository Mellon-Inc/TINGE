# TINGE

[![PyPI](https://img.shields.io/pypi/v/tingescan)](https://pypi.org/project/tingescan/)
[![Python](https://img.shields.io/pypi/pyversions/tingescan)](https://pypi.org/project/tingescan/)
[![Downloads](https://img.shields.io/pepy/dt/tingescan?label=downloads&color=red)](https://pepy.tech/projects/tingescan)
[![CI](https://github.com/Mellon-Inc/TINGE/actions/workflows/ci.yml/badge.svg)](https://github.com/Mellon-Inc/TINGE/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/Mellon-Inc/TINGE)](https://github.com/Mellon-Inc/TINGE/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/TINGE/blob/main/examples/quickstart.ipynb)

[日本語版はこちら](README_ja.md)

**Time-series Inspection for Nascent and Gradual Excursions**: see where, since when, and how
your sensor data left its usual state.

One call. No labels. CPU only.

![The signals of six sensors, drawn as time passes: the motor turns from grey to red first, then the gearbox, then the bearing](docs/images/quick_look.gif)

- **Where, since when, and how.** One call ranks the sensors by when they changed, dates each change
  and names its kind: wilder, more peaks, pulsing at 40 Hz
- **Up to nine angles on every sensor**, from level and spread to spectrum, rhythm and the relation to the
  other sensors, on one common scale: 1x is the edge of usual
- **Vibration and process data alike.** Takes short records at 20 kHz or one long table of
  temperatures and pressures
- **Fast.** 190,454 rows of 7 sensors take 0.6 s on one 2.1 GHz CPU core
- **Pure NumPy, SciPy and Matplotlib.** No deep learning, no GPU

## Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Your Own Data](#your-own-data)
- [How It Works](#how-it-works)
- [The Angles](#the-angles)
- [A Real Machine](#a-real-machine)
- [Evaluation](#evaluation)
- [API Reference](#api-reference)
- [Limitations](#limitations)
- [Status](#status)
- [Citation](#citation)
- [License](#license)

## Quick Start

```bash
pip install tingescan
```

Or run it in the browser:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/TINGE/blob/main/examples/quickstart.ipynb)

```python
import numpy as np
import tingescan as tg

# ── Six vibration sensors: 300 records of 2,048 samples ──────
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 2048, 6))

# ── A 40 Hz pulse grows in the motor, then spreads ───────────
names = ["pump", "motor", "gearbox", "bearing", "fan", "casing"]
onset = np.array([np.inf, 160, 200, 240, np.inf, np.inf])
pulse = 1 + np.sin(2 * np.pi * 40 * np.arange(2048) / 1000)
for i in range(300):
    X[i] *= 1 + np.outer(pulse, np.maximum(i - onset, 0) / 100)

# ── Learn the first 100 records, measure the rest ────────────
scan = tg.scan(X, usual=100, names=names, fs=1000)
print(scan)
```

```text
Scan: 6 sensors x 9 angles, 300 records (first 100 learned as usual)

sensor     now            began  what changed
motor      59x  138 records ago  spread: wilder
gearbox    31x   97 records ago  spread: wilder
bearing    22x   56 records ago  spread: wilder
fan      usual                -  -
casing   usual                -  -
pump     usual                -  -

Changed, first to change first: motor, gearbox, bearing
Figures: .plot(), .plot('motor')   All changes: .changes()
```

Four figures take you from the whole machine to a single frequency. A signal is grey while it is
usual and takes on colour as it departs. The line marks where the change begins:

```python
scan.plot()  # every signal, and where it changed
scan.plot("motor")  # one signal, seen from every angle
scan.compare("motor", "rhythm")  # one angle, usual against now
scan.replay("motor")  # is it rare? now against forgotten pieces of usual
```

![The signals of six sensors over 300 records: the change begins in the motor at record 161, then in the gearbox and the bearing](docs/images/quick_look.png)

![The signal of the motor above nine angles: spread, spikes, rhythm and relation left usual](docs/images/quick_look_motor.png)

| `scan.compare("motor", "rhythm")` | `scan.replay("motor")` |
|---|---|
| ![The motor now pulses at 40 Hz, 23 times as strongly as usual](docs/images/quick_look_rhythm.png) | ![The motor's spread strayed up to 70x, forgotten pieces of usual up to 1.1x](docs/images/quick_look_replay.png) |

## Installation

```bash
pip install tingescan
```

Python 3.11 or later. The package is `tingescan`; `tinge` on PyPI is another project. From source:

```bash
git clone https://github.com/Mellon-Inc/TINGE.git
cd TINGE
pip install .
```

## Your Own Data

```python
from pathlib import Path

import pandas as pd

# ── One long table: temperatures, pressures, currents ────────
df = pd.read_csv("sensors.csv", index_col="time", parse_dates=True)
scan = tg.scan(df, usual=20_000, window=180, step=90)

# ── One file per record: vibration ───────────────────────────
files = sorted(Path("records").glob("*.npy"))  # each (n_samples, n_sensors)
scan = tg.scan((np.load(f) for f in files), usual=240, fs=20_000)

# ── A batch process: learn whole normal runs as well ─────────
scan = tg.scan(run, usual=600, earlier_runs=[monday, tuesday])
```

The choice that matters most is `usual`: how many records, or rows of a table, to learn from. Take a
stretch that holds everything the machine normally does, and at least 50 records.
[The guide](docs/guide.md) covers standstills, setpoints, seasons and how much to learn.

## How It Works

Let `v` be what one angle reads on one record of one sensor. TINGE measures how far `v` lies from its
usual values, in units of how far it strayed while the machine was running normally:

```
distance = |v − median| / (spread × edge)
```

![From the records of the motor to one angle, to the distance on nine angles, to the time at which it changed](docs/images/how_it_works.png)

1. **Describe.** Every record is summarised from up to nine [angles](#the-angles). A running median
   over the latest records steadies each of them
2. **Learn usual.** The first half of the usual records sets the median and the spread (scaled MAD) of
   every angle. The second half sets the edge: the farthest that a normal record strayed, plus a margin,
   and at least two spreads (one for the spectrum). In process data the margin grows as less was learned
3. **Measure.** Every later record gets a distance on every angle. `1x` is the edge of usual
4. **Decide.** A change has to last: 80% of the next `hold` records beyond the edge, at 3x typical
   variation or more. In vibration, the two most changed angles of a sensor decide, averaged on a log
   scale (`level` and `relation` are shown and not counted). In process data, each sensor is predicted
   from all the others, and mainly what the prediction misses decides, so that a somewhat larger load,
   which moves all sensors together, stays usual
5. **Date.** A change begins where the first of these angles passed its edge, less half of what the running
   median and the record look back over. In process data, any other sensor that left usual since then, or
   went farther out than before, and is still out, is part of the change. Sensors are listed in the order
   in which they changed, those last
6. **Replay.** Pieces of usual are forgotten one at a time and measured as if they were new, which shows
   how far a healthy machine strays under the same test

## The Angles

| angle | what it looks at |
|---|---|
| `level` | average value |
| `spread` | how much it varies |
| `trend` | drift inside a record |
| `skew` | lopsidedness |
| `spikes` | sharp peaks |
| `smoothness` | how alike neighbouring samples are |
| `spectrum` | which frequencies carry the energy (records of 256 samples or more) |
| `rhythm` | regular pulsing of the amplitude (records of 2,048 samples or more) |
| `relation` | what the other sensors predict (two sensors or more) |
| `moves` | sudden moves that neither its own past nor the other sensors explain (a long table of two slow sensors or more) |

Add your own: a function that turns one record into one number per sensor, or one of the
[transforms](docs/parts.md). It appears in the table and the figures like the built-in ones.

```python
scan = tg.scan(
    X,
    usual=100,
    angles={
        "peak": lambda record: np.abs(record).max(axis=0),
        "slope": tg.Slope(window=31),
    },
)
```

## A Real Machine

Four weeks of the air compressor of a metro train
([MetroPT-3](https://doi.org/10.24432/C5VW3R), CC BY 4.0), three of them learned as usual:

![The signals of seven sensors of an air compressor over four weeks, and the last 14 hours close up: six of the seven change on the last day](docs/images/air_compressor.png)

An air leak was reported from 14:30 to 19:00 on the last day. The compressor, which had switched every few
minutes, pumps without a break from 14:25. TINGE dates the change in `H1`, `TP2`, `Motor_current` and
`Oil_temperature` to 14:27, and that in the pressures `TP3` and `Reservoirs` to 15:42. These dates are found
looking back: a scan that ends at 15:50 lists no change yet. Blank stretches are gaps in the recording. Over
the seven months of the recording, on which the settings were tuned, it marks two of the four reported leaks,
both after they began, and 1 of 21 normal weeks.
[`examples/air_compressor.py`](examples/air_compressor.py) downloads the data and reproduces the figure.

The same step by step:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/TINGE/blob/main/examples/air_compressor.ipynb)

## Evaluation

Share of cases that TINGE marks on public data. None of these cases had a part in setting its rules; other
wells of the oil collection had.

| data | events marked | normal stretches marked |
|---|:---:|:---:|
| [Oil wells](https://doi.org/10.6084/m9.figshare.29205836), 14 wells at sea, slow drifts counted apart | 18 of 32 (56%) | 6 of 60 (10%) |
| [Batch distillation](https://doi.org/10.5281/zenodo.22250958), laboratory column | 30 of 37 (81%) | 34 of 72 (47%) |

The targets, set beforehand, were 70% of events and at most 10% of normal stretches; neither set met
both. A batch differs from its start to its end: with one more normal run learned
(`earlier_runs`), the column gives 27 of 37 and 4 of 72, a setting tried after the first result.

Beside another method, on cases of which about half were chosen for their fault, TINGE marked 8 of 54
[district heating](https://doi.org/10.5281/zenodo.19496480) records that end in a fault report and 0 of 65
others, and 104 of 348 [hard disks](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)
that failed and 25 of 389 that kept running. Where failures are rare, most marks would be on healthy
machines. [docs/evidence.md](docs/evidence.md) has the protocol, all judgements and the baselines.

## API Reference

### `tg.scan(X, usual=0.25, *, names, time, unit, fs, window, step, smooth, hold, common, angles, earlier_runs)`

| parameter | description |
|---|---|
| `X` | records `(n_records, n_samples, n_sensors)`, an iterable of records, or a table `(n_times, n_sensors)` |
| `usual` | records, or rows of a table, to learn from: a count, or a share of `X` |
| `names`, `time`, `unit` | sensor names and times; taken from a DataFrame |
| `fs` | samples per second inside a record, to name frequencies in Hz |
| `window`, `step` | rows per record of a table, and rows from one record to the next |
| `smooth`, `hold` | records in the running median, and records that a change must last |
| `common` | take away what most sensors share, for five or more alike sensors |
| `angles` | angles of your own, by name |
| `earlier_runs` | whole normal runs to learn before `X` |

**Returns** a `Scan`:

| member | description |
|---|---|
| `print(scan)`, `.to_frame()` | the table, as text or as a pandas DataFrame |
| `.changed` | names of the changed sensors, first to change first |
| `.changes()` | the latest lasting change of every sensor and angle |
| `.plot()`, `.plot(sensor)` | all signals, or one above its angles, with the beginning of every change |
| `.compare(sensor, angle)` | usual against now |
| `.replay(sensor, angle=None)` | now against forgotten pieces of usual |

Figures are Matplotlib figures: a notebook shows them, and `.savefig("name.png")` saves them.

Also in the package: [transforms and detectors](docs/parts.md) that give one anomaly score per time, and
an experimental estimate of the [time left](docs/time-left.md) from past failures, tested on simulated
engines only.

## Limitations

- **Changes, not failures.** TINGE shows changes and does not predict failures. A new product, load or
  season is a change too, and many faults leave no mark. Read a mark as a place to look
- **Slow drifts.** Salt deposits that build up over days in the oil wells were marked in 4 of 28 cases
- **Sensors that change together.** In process data, sensors on one part that still follow each other can
  go unmarked. `scan.changes()` lists them
- **Averages of vibration.** In fast signals `level` is shown and not counted; `scan.changes()` lists it
- **Setpoints.** In process data, a sensor that never moved while usual is reported when it
  first moves, and not judged

## Status

An early release. The API may still change before version 1.0. [CHANGELOG.md](CHANGELOG.md) lists what
changed.

## Citation

If you use TINGE in your research, please cite:

```bibtex
@software{tinge2026,
  title  = {{TINGE}: Time-series Inspection for Nascent and Gradual Excursions},
  author = {{Mellon Inc.}},
  year   = {2026},
  url    = {https://github.com/Mellon-Inc/TINGE}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
