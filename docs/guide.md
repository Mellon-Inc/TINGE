# Guide: scanning your own data

## What to learn from

`usual` says how many records, or rows of a table, are learned from the start of the data. Choose a
stretch in which the machine ran normally in all its usual ways. What is missing from it, such as a
second product or the summer, is marked as a change later.

- Learn 50 records or more, or 200 if they overlap, as they do by default in a long table.
- In a slow table, the less was learned, the larger a change must be to be marked. With 200 records'
  worth of rows, a sensor must go twice as far beyond its usual range as with very many; with 80, three
  times.
- Sensors that each wander slowly on their own, with no load in common, need a stretch that is long
  compared with their swings. A warning tells when slow sensors have hardly gone up and down in the part
  of `X` learned as usual. It is not given with `earlier_runs`.

A process that starts, runs and ends, such as a batch, changes all the time, and its beginning does not
show what is usual later. Give it whole normal runs too, if possible made under the same conditions:
`tg.scan(run, usual=600, earlier_runs=[monday, tuesday])`. They are learned together with the first rows
of `run`; the table and the figures are about `run` only. For a plant that runs without a break, learn
the stretch right before instead.

## Records and tables

- **Records** are short stretches taken again and again, such as a second of vibration every ten minutes
  or one machine cycle after another. Pass an array of shape `(n_records, n_samples, n_sensors)`, or a
  generator that reads one file after another. Records shorter than 256 samples are kept in memory
  whole, also when they come from a generator.
- **One long table** of shape `(n_times, n_sensors)` is cut into records of `window` rows. Column names
  and a date index are used. If the recording has pauses, use a date index or pass `time=`, or what
  happened during a pause looks like a sudden move.

Records in which most of the sensors that usually move stand still, as when the machine is off, are left
out, and the table says how many (`scan.left_out`). Sensors that keep trembling when the machine is off
are not recognised: leave such records out yourself.

## Reading the results

- `now` in the table (`59x`) is the distance from usual, on the angle that is farthest out: `1x` is the edge
  of usual. The colours of the figures show the same number.
- `scan.plot()` draws the signals themselves, grey while they are usual, and coloured where they stay out for
  long. The line is `began`: where the first of the angles that count passed its edge of usual, put back by
  half of what the running median and the record look back over, but never into the time before a
  pause or a standstill. A change in the last sixth of the recording is drawn again close up.
- What counts as a change is stricter than what is coloured. It has to last, at 3x the typical variation or
  more (`SensorChange.size`). Colour without a line is a sensor that was outside for a while, and "not
  counted" in the table is one that is outside now. Neither is a change by itself.
- In `scan.plot(sensor)`, every angle has a beginning of its own, so its dates can differ from the table's. In
  a table of slow signals, a blue line shows what the other sensors predict, if the sensor has left it.
- `began` is when the change that is there now began. If the sensor left usual and came back before that,
  the table says so: "2nd time". The figures mark every beginning.
- Read a mark as a place to look, not as a warning, and do not read "usual" as "nothing changed".
- `scan.replay` explains a change. It does not decide which sensors are listed.
- `common=True` takes away what most sensors share, such as a new product or season, for five or more
  alike sensors.
- TINGE compares the sensors of one machine. It does not tell which of several machines will fail.

## Slow signals

In a table of slow signals, and in records shorter than 256 samples, `relation` counts most: every sensor
is predicted from all others at the same moment, and it has changed when it stops following them. So a
sensor that moves on its own is marked even if it stays within its usual range, and a somewhat larger load
that moves all sensors together is not. The other angles are shown, but count only for a sensor that the
others never predicted, or where they are far out (over 8x), and then by the share of the sensor's
variation that the others leave unexplained. Your own angles always count.

Once one sensor has changed, the others are read with it: any sensor that left its own usual since then, was
out for most of the time and is out now is listed as well, after it. A sensor that was out already is listed
only if it is farther out than in the `hold` records before. In the air compressor of the README, `H1` is the
one that counts by itself, and five others changed with it. A sensor that is out while nothing else has
changed is only shown, as "not counted".

When somebody turns a valve by hand, the flow follows it as always, and `relation` can miss it. `moves`
looks for that: it predicts how every sensor moves over a third of a record from where all sensors stood
before, where they were heading, and how the others move meanwhile. It counts as much as `relation`. It is
not there with fewer than 15 usual rows per sensor, or when most stretches without a pause are shorter
than a record.

- A sensor that never moved while usual, such as a setpoint or a switch, is not judged when it moves:
  nothing was learned about how rare that is. The table says when it first moved. Changes that begin right
  after it may be the machine's answer to it.
- A sensor that stops following the others is left out of what they are compared with, so that healthy
  sensors are rarely marked for it. With two sensors, with two that only follow each other, or when half
  of them change at once, TINGE cannot tell who left whom. When a sensor turns noisy, those that follow it
  are marked more often.
- Sensors that change together and still follow each other can go unmarked: five of 20 simulated sensors
  on one part were missed when the load of that part swung three times wider. `scan.changes()` lists such a
  change, and a scan of one sensor alone often marks it.
- A load far beyond anything learned marks many sensors.

## Fast signals

In fast signals, such as vibration, the angles of each sensor count, except `level` and `relation`: these
are only shown, and `scan.changes()` lists them. One fault moves the `relation` angle of healthy sensors
too: read it together with the others.

Records of 256 samples or more are treated as fast signals, also those cut from a table with such a
`window`. For temperatures, pressures and the like, keep `window` below 256 rows. Without
`window` it is estimated from the data and can be larger; then set it yourself.
