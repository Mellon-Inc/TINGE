# Changelog

## 0.1.1 (2026-12-25)

- **Figures**: `scan.plot()` and `scan.plot(sensor)` now draw the signals themselves, grey while usual and
  coloured where they stay outside, with a line where each change begins. A change near the end of the
  recording is drawn again close up, the axis shows the dates or record numbers of your data, and in slow
  signals a line shows what the other sensors predict. No figure has a caption any more
- **Changed: one number.** `now` in the table, `SensorChange.distance` (new) and the colours are the distance
  from usual, where 1x is the edge. The table used to show the change next to typical variation, which is
  still in `SensorChange.size`
- **Changed: dates.** `began` is where a change first showed in the signal. It used to be the later record from
  which it was large enough to count
- **Changed: sensors that change together.** In slow signals, the table now also lists the sensors that left
  their own usual together with one that changed. Whether anything is listed at all is decided as before
- **Fix**: in Jupyter, when a figure of TINGE was the first figure of a session, ordinary Matplotlib plots
  did not appear afterwards
- **Docs**: two notebooks that open in Google Colab (a quick start, and the air compressor of a metro
  train), a Japanese README, an animated first figure, a figure of the method and this changelog

## 0.1.0 (2026-12-24)

First release.

- **`tg.scan`** learns the first records of a machine as usual and measures every later one from up to
  nine angles. It takes vibration records, or one long table of slow signals
- **Figures**: heat maps of all sensors and of one sensor from every angle, usual against now, and now
  against forgotten pieces of usual
- **Angles of your own**, whole normal runs to learn from (`earlier_runs`), and the results as a pandas
  DataFrame
- Transforms and detectors that give one anomaly score per time ([docs/parts.md](docs/parts.md)), and an
  experimental estimate of the time left ([docs/time-left.md](docs/time-left.md))
