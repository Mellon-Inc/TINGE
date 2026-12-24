# TINGE

See what stopped being usual in your sensor data: where, since when, and how.

![One sensor of a machine seen from nine angles: spread, spikes, rhythm and relation left usual, the others did not](docs/images/quick_look_motor.png)

TINGE learns the first records of a machine as *usual* and measures every later one
against them, from several angles: how much a sensor varies, how peaky it is, which
frequencies carry its energy, how it relates to the other sensors, and more. The answer is
a table and four figures. No labels and no thresholds are needed.

It shows changes. It does not predict failures, it misses changes, and it marks some of normal
operation: [how well it does](#how-well-it-does) says how often.

Status: an early release. The API may still change before version 1.0.

## Install

Python 3.11 or later. The package is called `tingescan`; `tinge` on PyPI is another project:

```bash
pip install tingescan
```

## Quick look

```python
import numpy as np
import tingescan as tg

# made-up vibration: 300 records of 2048 samples from 3 sensors; the motor starts to pulse
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 2048, 3))
pulse = 1 + np.sin(2 * np.pi * 40 * np.arange(2048) / 1000)
for i in range(200, 300):
    X[i, :, 1] *= 1 + (i - 200) / 100 * pulse

scan = tg.scan(X, usual=100, names=["pump", "motor", "fan"], fs=1000)
print(scan)
```

```text
Scan: 3 sensors x 9 angles, 300 records (first 100 learned as usual)

sensor    now           began  what changed
motor     33x  81 records ago  spread: wilder
pump    usual               -  -
fan     usual               -  -

Changed, first to change first: motor
Figures: .plot(), .plot('motor')   All changes: .changes()
```

`33x` is the size of the change next to the sensor's usual variation, and a change begins when
it stays at 3x or more. Three figures show it:

```python
scan.plot()  # where and since when: every sensor over time
scan.plot("motor")  # how: one sensor from every angle, the figure at the top
scan.compare("motor", "rhythm")  # one angle, usual against now
```

![Every sensor over time: motor changed 81 records ago, pump and fan are usual](docs/images/quick_look.png)

![The motor now pulses at 40 Hz, 15 times as strongly as usual](docs/images/quick_look_rhythm.png)

A fourth figure shows how rare the change is. It forgets one piece of usual at a time, learns from
the rest and measures the piece as if it were new. A healthy machine strays past what is remembered
then, too, and the figure shows whether the records after usual went farther. It explains a change, and
does not decide which sensors are listed:

```python
scan.replay("motor")  # after usual against pieces of it, on the angle that changed most
```

![The motor's spread strayed up to 45x, forgotten pieces of usual up to 1.2x](docs/images/quick_look_replay.png)

They are matplotlib figures: a notebook shows the one a cell ends with, and `.savefig("name.png")`
saves them. The figure of one sensor gives each angle a scale of its own, on which a change begins at
1x, the edge of usual, so its dates can differ from the table's. `scan.changes()` lists every lasting
change of every sensor and angle, and `scan.to_frame()` gives the table as a pandas DataFrame.

## Your own data

`tg.scan` takes two kinds of data:

- **Records**: short stretches taken again and again, such as a second of vibration every
  ten minutes or one machine cycle after another. Pass an array of shape
  `(n_records, n_samples, n_sensors)`, or a generator that reads one file after another:
  `tg.scan((np.load(f) for f in files), usual=240, fs=20000)`.
- **One long table** of shape `(n_times, n_sensors)`, such as temperatures and pressures in a
  DataFrame. It is cut into records of `window` rows. Column names and a date index are used:
  `tg.scan(df, usual=20_000, window=180, step=90)`.

`usual` says how many records, or rows of a table, to learn from. Choose a stretch in which the
machine ran normally in all its usual ways, 50 records or more, or 200 if they overlap as they do by
default in a long table. What is missing from it, such as
a second product or the summer, will be marked as a change later.

A process that starts, runs and ends, such as a batch, changes all the time, and its beginning does
not show what is usual later. Give it whole normal runs too, if possible made under the same
conditions: `tg.scan(run, usual=600, earlier_runs=[monday, tuesday])`. They are learned together with
the first rows of `run`; the table and the figures are about `run` only. For a plant that runs without
a break, learn the stretch right before instead.

A warning tells when slow sensors have hardly gone up and down in the part of `X` learned as usual. It
is not given with `earlier_runs`.

## A real machine

[`examples/air_compressor.py`](examples/air_compressor.py) downloads seven months of data from the
air compressor of a metro train (208 MB, [MetroPT-3](https://doi.org/10.24432/C5VW3R), CC BY 4.0;
it needs pandas), learns three weeks as usual and looks at the week after, which ends in an air leak:

```python
# part: four weeks, one row every 10 seconds; the first n_usual rows are the three weeks.
# Records of 30 minutes, one every 15; a running median over 4 records calms them, and a
# change counts when it lasts 16 records, or fewer at the end of the data
scan = tg.scan(part, usual=n_usual, window=180, step=90, smooth=4, hold=16)
```

```text
Scan: 7 sensors x 8 angles, 1,908 records (first 1,405 learned as usual)
Left out: 207 records in or next to a standstill

sensor             now          began  what changed
H1                  3x  3.0 hours ago  spread: calmer
Reservoirs          6x              -  not beyond the edge of usual
TP3                 6x              -  not beyond the edge of usual
Oil_temperature     6x              -  not beyond the edge of usual
TP2              usual              -  -
DV_pressure      usual              -  -
Motor_current    usual              -  -

Changed, first to change first: H1
Figures: .plot(), .plot('H1')   All changes: .changes()
```

![Seven sensors of an air compressor over four weeks: H1 changed three hours before the end](docs/images/air_compressor.png)

White stripes are gaps in the recording and records left out. The leak was reported from 14:30 to
19:00, where the data shown here end. That day, until 14:25, the compressor went back and forth
between pumping and idling every few minutes; then it pumped without a break until 18:53. That is why
H1 became *calmer*. The pressure in the reservoirs fell from about 10 to about 6. Reservoirs and TP3
had briefly been even farther from what the others predict during the three weeks learned, so their
change is large but not marked. TINGE dates the change to 15:57, almost an hour and a half after
the reported start.

Four leaks were reported in these seven months. TINGE marks two, both after the reported start,
and nothing in the other two. It also marks 1 of 21 normal weeks. Its settings were tuned on these
data.

## The angles

| angle | what it looks at |
|---|---|
| `level` | average value |
| `spread` | how much it varies |
| `trend` | drift inside a record |
| `skew` | lopsidedness |
| `spikes` | sharp peaks |
| `smoothness` | how alike neighbouring samples are |
| `spectrum` | which frequencies carry the energy (records of 256 samples or more) |
| `rhythm` | regular pulsing of the amplitude (records of 2048 samples or more) |
| `relation` | what the other sensors predict (two sensors or more) |
| `moves` | sudden moves that neither its own past nor the other sensors explain (a long table of two slow sensors or more) |

Add your own next to these: a function that turns one record into one number per sensor, or one
of the [transforms](docs/parts.md), whose output is summed up by its mean and spread. They appear
in the table and the figures like the built-in ones, and count towards the size of a change:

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

In a table of slow signals, and in records shorter than 256 samples, `relation` counts most: every
sensor is predicted from all others at the same moment, and it has changed when it stops following
them. The other angles are shown, but count only for a sensor that the others never predicted, or
where they are far out (over 8x in the figure of one sensor), and then by the share of the sensor's
variation that the others leave unexplained. Your own angles always count. So
a sensor that moves on its own is marked even if it stays within its usual range, and a somewhat
larger load that moves all sensors together is not. In fast signals, such as vibration, the angles of
each sensor count and `relation` is only shown.

When somebody turns a valve by hand, the flow follows it as always, and `relation` can miss it.
`moves` looks for that: it predicts how every sensor moves over a third of a record from where all
sensors stood before, where they were heading, and how the others move meanwhile. It counts as much
as `relation`. If the recording has pauses, use a date index or pass `time=`, or what happened during
a pause looks like a sudden move. `moves` is not there with fewer than 15 usual rows per sensor, or
when most stretches without a pause are shorter than a record.

## How well it does

Read a mark as a place to look, not as a warning, and do not read "usual" as "nothing changed".
The present rules were judged twice on real machines they had never seen, with pass lines set
beforehand, and did not pass: on a
[batch distillation column in a laboratory](https://doi.org/10.5281/zenodo.22250958) and on 14
[oil wells at sea](https://doi.org/10.6084/m9.figshare.29205836), after tuning on other wells of the
same collection.

| | line | distillation | oil wells |
|---|---|---|---|
| things that happened, marked | 70% | 30 of 37 (81%) | 18 of 32 (56%) |
| normal stretches marked | at most 10% | 34 of 72 (47%) | 6 of 60 (10%) |
| gap between these two shares, in points; best of four simple rules | no smaller | 34; 54 | 46; 39 |
| the first sensor listed had begun about when it happened | 60% | 19 of 37 (51%) | 12 of 32 (38%) |
| a sensor named in the log among the first three | 50% | 14 of 28 (50%) | not known |

- In the wells it missed 14 of the 32. Marking a mean that is 3 times its usual spread away finds 9 of
  these, but also marks 38 of the 60 normal stretches. Deposits that take days to build up are not
  among the 32: it marked 4 of 28.
- The 10% in the wells is reached only because one well, with 18 of the 60 normal stretches, has no
  mark. Without that well it is 6 of 42 (14%).
- A batch changes from its start to its end, so the first part of one run is not all that is usual.
  With one more normal run learned (`earlier_runs`), the same rules marked 27 of the 37 disturbances
  and 4 of the 72 normal stretches. That was tried after the judgement, so it proves nothing yet, but
  it shows what matters most: **learn from a stretch that holds everything the machine normally does.**

Later the same rules were run beside another method on two more sets of data, with no pass lines of
their own. In district heating, 8 of the 54 weeks up to the report of a fault and 0 of 65 normal ones
had marks; in hard disks, 104 of 348 that failed and 25 of 389 that kept running. So most faults came
without a mark. And about half of these cases were chosen because something failed: where failures are
rare, most marks would be on healthy machines.

[docs/evidence.md](docs/evidence.md) has every judgement on public data so far, on wind turbines, an
air compressor, a testbed, this column and these wells, and that comparison, with the numbers of
simpler rules next to them.

## Good to know

- A change is not a failure. A new product, load or season also stops being usual.
  `common=True` takes away what most sensors share, for five or more alike sensors.
- It compares sensors of one machine. It does not tell which of several machines will fail.
- Records in which most of the sensors that usually move stand still, as when the machine is
  off, are left out, and the table says how many (`scan.left_out`). Sensors that keep trembling
  when the machine is off are not recognised: leave such records out yourself.
- `began` is when the change that is there now began. If the sensor left usual and came back
  before that, the table says so: "2nd time". The figures mark every beginning.
- Records shorter than 256 samples are kept in memory whole, also when they come from a generator.

In slow tables:

- A sensor that never moved while usual, such as a setpoint or a switch, is not judged when it moves:
  nothing was learned about how rare that is. The table says when it first moved. Changes that
  begin right after it may be the machine's answer to it.
- The less was learned, the larger a change must be to be marked. With 200 records' worth of rows, a
  sensor must go twice as far beyond its usual range as with very many; with 80, three times.
- A sensor that stops following the others is left out of what they are compared with, so that
  healthy sensors are rarely marked for it. With two sensors, with two that only follow each
  other, or when half of them change at once, TINGE cannot tell who left whom. When a sensor
  turns noisy, those that follow it are marked more often.
- Sensors that change together and still follow each other can go unmarked: five of 20 simulated
  sensors on one part were missed when the load of that part swung three times wider.
  `scan.changes()` lists such a change, and a scan of one sensor alone often marks it.
- A load far beyond anything learned marks many sensors.
- Sensors that each wander slowly on their own, with no load in common, are marked more often
  while nothing is wrong: learn from a stretch that is long compared with their swings.

In fast signals one fault moves the `relation` angle of healthy sensors too: read it together with
the others.

## More

- [Transforms and detectors](docs/parts.md): the pieces underneath, for one anomaly score per time.
- [Time left](docs/time-left.md) (experimental): given past failures, how long before them the
  machine looked like it does now. Tested on simulated engines only.
- [Evidence](docs/evidence.md): what it found and missed on public data.

## License

Apache License 2.0. See [LICENSE](LICENSE).
