# Time left (experimental)

If you know when the machine failed or needed maintenance before, `TimeLeft` tells how long
before those events it looked like it does now. It lives in `tingescan.experimental`, and may
change or go away:

```python
from tingescan.experimental import TimeLeft, split_at

past, now = split_at(df, events=["2026-03-02 08:00", "2026-07-19 14:30", "2026-11-05 09:10"])
settings = dict(usual=2000, window=60, step=15, smooth=5)  # the same for every scan
left = TimeLeft().fit([tg.scan(run, **settings) for run in past])
print(left.predict(tg.scan(now, **settings)))  # a range, and the past runs most like now
left.precursors()  # what had changed when the past events came
left.plot(tg.scan(now, **settings)).savefig("time_left.png")
```

The running machine may have little data yet: give its scan a smaller `usual`.

It was tested on simulated engines only (NASA C-MAPSS), never on a real machine
(`benchmarks/time_left/`). Median error in cycles on the official test engines, for
`TimeLeft` / age only / boosting, and how often the 80% range held the truth:

| past failures given | FD001 | FD003 | FD002, six operating conditions | FD004, six operating conditions |
|---|---|---|---|---|
| 3 | 22 / 28 / 16, 63% | 31 / 46 / 18, 42% | 23 / 35 / 29, 72% | 37 / 60 / 35, 64% |
| 10 | 18 / 26 / 14, 76% | 23 / 33 / 14, 82% | 20 / 31 / 25, 84% | 30 / 45 / 29, 70% |
| 30 | 18 / 23 / 12, 90% | 21 / 29 / 13, 88% | 22 / 30 / 22, 89% | 27 / 40 / 25, 83% |
| 100 | 16 / 24 / 10, 86% | 22 / 32 / 10, 84% | 18 / 29 / 21, 90% | 29 / 41 / 24, 84% |

"Age only" is the median life of the past engines that lived longer, minus the age.
"Boosting" is gradient boosting on similar features, trained on the time left capped at 125
cycles: closer on most of the data, if one number is all you need. `TimeLeft` adds a range and
the past runs behind it.

- With fewer than 3 past events it gives no number, only the most similar past moments. With
  fewer than 10 the range is often too narrow, and even with 10 a single set can be far off.
- When it is wrong, the event usually comes sooner than it says: about 2 answers in 3 were
  later than the truth.
- It knows only the kinds of failure it was given: a machine that fails in a new way gets an
  answer too, and a wrong one.
