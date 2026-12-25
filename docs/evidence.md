# Evidence: what TINGE finds, and what it misses

These are the judgements of `tg.scan` on public data. Each ran once, on data that had no part in
setting the rules, with pass lines drawn beforehand. **None has passed.** Data that have been judged
on are used for tuning afterwards, so later numbers on them prove nothing.

| | data | rules | pass lines |
|---|---|---|---|
| 1 | wind turbines, farms A and B | first | not reached |
| 2 | an air compressor | first | not reached |
| 3 | wind turbines, farm C | marking less in normal operation | not reached |
| 4 | a testbed under attack, HAI 22.04 | rebuilt, without `moves` | not reached |
| 5 | the same testbed a year later, HAI 23.05 | with `moves` | one of three reached |
| 6 | a batch distillation column | the present ones | one of three reached |
| 7 | 14 oil wells at sea | the present ones | none of two reached |

## The first rules

The rules that decide what counts as a change were set while looking at the three run-to-failure
tests of the NASA IMS bearings, where a bearing that broke comes first in all three. Two judgements
followed.

**1. Wind turbines** ([CARE to Compare](https://zenodo.org/records/15846963), farms A and B, the 18
faults whose part has a sensor of its own). There were marks in 4 of 18 records before a fault and
in 4 of 19 normal ones. A sensor of the faulty part came among the first three of the table in 5 of
the 18 (by chance: about 2).

**2. An air compressor**
([MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)). The first mark fell within
12 hours before, or during, 1 of 4 reported air leaks, and there were marks in 9 of 21 normal weeks.
Marking what leaves the mean by 3 standard deviations gives 3 of 4, and 11 of 21.

## Marking less in normal operation

The rules were then changed to mark less in normal operation. On the same data that made 0 of 19
normal records of the turbines and 4 of 21 normal weeks of the compressor. The price: 2 of the 4 air
leaks got no mark at all any more, 1 before.

**3. Wind turbines, farm C**, whose sensor values had not been looked at before: 27 records before a
fault and 31 normal ones, about 220 sensors each.

- A sensor of the faulty part came among the first three in 5 of the 18 faults whose part has a
  sensor of its own (by chance: about 2). Sorting by how far the mean of the last week had moved, in
  standard deviations, gives 6.
- There was a mark on at least one sensor in 13 of 31 normal records, and in 22 of 27 before a
  fault. But, as a look afterwards showed, in 20 of these 27 the turbine spent more than a quarter of
  the last day neither running normally nor idling, against none of the 31. Among the other 7, marks
  are as common as in normal records (3 of 7).

## Following the other sensors

So the way of finding changes was rebuilt: `relation` is now learned from single samples and counts
most in slow tables. On the data above, now used for tuning:

| | before | rebuilt |
|---|---|---|
| changes added by hand, changed sensor among the first three | 119 of 250 | 212 of 250 |
| changes added by hand, mark within 2 days | 38 of 250 | 149 of 250 |
| real turbine faults, a sensor of the faulty part among the first three | 10 of 36 | 12 of 36 |
| normal turbine records with a mark | 13 of 50 | 11 of 50 |
| air leaks marked within 12 hours before, or during | 1 of 4 | 2 of 4 |
| normal weeks of the compressor with a mark | 4 of 21 | 3 of 21 |

The changes added by hand were five kinds (a step, a drift, noise, a slower response, a loss of step
with the others), each to one sensor in each of the 50 normal turbine records. Sorting by the mean
finds the changed sensor among the first three in 35 of the 250. Real faults gained little. Both marked
air leaks were marked after their reported start.

**4. A testbed under attack** ([HAI 22.04](https://github.com/icsdataset/hai)): a boiler, a turbine
and water treatment, in which 58 attacks changed known values at known times. The settings had been
chosen on an earlier recording of the same testbed, HAI 21.03.

| | line | result |
|---|---|---|
| attacks marked, halfway through each | 70% | 29 of 58 (50%) |
| normal stretches marked | at most 10% | 1 of 55 (2%) |
| first sensor listed had begun within 60 seconds of the attack | 60% | 25 of 58 (43%) |
| first sensor listed belongs to the attacked process, attacks on one process | 75% | 19 of 43 (44%) |

- Four simple rules on the mean and the standard deviation, at three and five times their usual
  spread, marked 7 to 36 attacks and 0 to 24 normal stretches:

  | rule | attacks | normal stretches |
  |---|---|---|
  | mean, 3 times | 36 of 58 | 24 of 55 |
  | mean, 5 times | 7 of 58 | 0 of 55 |
  | standard deviation, 3 times | 30 of 58 | 10 of 55 |
  | standard deviation, 5 times | 14 of 58 | 3 of 55 |

- The attacked process: sorting by the mean names it in 35 of the 43, and always naming the boiler in
  32. In the 24 that TINGE got wrong, nothing was marked.
- In 45 attacks the changed value is known and moves in the record. It came among the first three
  sensors in 18 of them (in 7 of these nothing was marked), about as often as with sorting by the
  change in standard deviation (19).

So a mark was rarely wrong there, but no mark does not mean that nothing changed.

## Moves for no known reason

Most of the attacks without a mark moved nothing far beyond its usual range, probably because the
rest of the plant followed a valve or a setpoint as always. So the angle `moves` was added: it
predicts how every sensor moves over a third of a record from the recent past of all sensors and from
the moves of the others. No rule for what counts as a change was altered. The times of the rows were
passed as well, so that the joints between the usual recordings are not taken for moves. On the data
above, now all used for tuning:

| | before | with `moves` |
|---|---|---|
| HAI 21.03: attacks marked | 44 of 50 | 48 of 50 |
| HAI 21.03: normal stretches marked | 0 of 47 | 3 of 47 |
| HAI 22.04: attacks marked | 29 of 58 | 47 of 58 |
| HAI 22.04: normal stretches marked | 1 of 55 | 3 of 55 |
| HAI 22.04: first sensor listed had begun within 60 seconds of the attack | 25 of 58 | 42 of 58 |
| HAI 22.04: first sensor listed belongs to the attacked process | 19 of 43 | 29 of 43 |
| HAI 22.04: changed value among the first three sensors | 18 of 45 | 26 of 45 |
| changes added to turbine records: the changed sensor among the first three | 212 of 250 | 216 of 250 |
| changes added to turbine records: marked | 198 of 250 | 204 of 250 |
| changes added to turbine records: began within two days | 149 of 250 | 163 of 250 |
| real turbine faults, a sensor of the faulty part among the first three | 12 of 36 | 11 of 36 |
| normal turbine records with a mark | 11 of 50 | 13 of 50 |
| air leaks marked within 12 hours before, or during | 2 of 4 | 2 of 4 |
| normal weeks of the compressor with a mark | 3 of 21 | 3 of 21 |

It helps where something is moved suddenly, and does nothing for the slow faults of the turbines and
the compressor, where it marks slightly more of the normal records. On HAI 22.04 it would still miss
the line for the attacked process (75%), and sorting by the mean names it more often (35 of 43).

**5. The same testbed a year later** ([HAI 23.05](https://github.com/icsdataset/hai), 52 attacks).
Every one of these attacks touches the boiler, so always naming the boiler would reach the line for
the attacked process. The third line asks for the changed value itself instead.

| | line | result |
|---|---|---|
| attacks marked, halfway through each | 70% | 32 of 52 (62%) |
| normal stretches marked | at most 10% | 11 of 51 (22%) |
| first sensor listed had begun within 60 seconds of the attack | 60% | 20 of 52 (38%) |
| changed value among the first three sensors, where it is known and moves in the record | 50%, and no fewer than either simple order | 21 of 34 (62%); by the change in standard deviation 12, in mean 2 |

The first two rows are one line. It also asked for a gap between the two shares no smaller than that
of any simple rule, and this part was reached: 40 points, against 23 for the best of them.

| rule | attacks | normal stretches |
|---|---|---|
| mean, 3 times | 29 of 52 | 24 of 51 |
| mean, 5 times | 11 of 52 | 4 of 51 |
| standard deviation, 3 times | 18 of 52 | 6 of 51 |
| standard deviation, 5 times | 7 of 52 | 1 of 51 |

What was found when looking for the reasons afterwards:

- The attacked process, without a line: in the 46 attacks on the boiler alone, the first sensor
  listed belongs to it in 17, and nothing was marked in 19. Sorting by the mean gives 11.
- Of the 32 marks, 20 began within 60 seconds of the attack, one 89 seconds after its start, and 11
  more than a minute before it. Those 11 show some other change.
- One change accounts for five of these 11 and for four of the 11 marks in normal stretches: a
  setpoint fell to zero 30 seconds after an attack began and stayed there until the end of the
  recording. Without it, 7 of 47 normal stretches are marked, still above the line.
- In five of these seven, a setting or a command that is rarely changed had been changed. In two of
  the five another setting is listed first, which had not moved. An operator who changes a setting
  and an attacker who does look the same.
- Nothing was marked in 20 attacks. Four of them changed only values inside the controller. In 13 the
  changed value moves in the record, and in 7 of these it was at the top of the table: its change
  was large enough, but stayed within the edge of what that sensor had done while usual.

So on this recording the order of the table told where to look more often than simple orders do. In
judgements 3 and 4 it did not. The marks do not tell reliably whether something is wrong.

## Marking less when little was learned

The last judgement marked too many normal stretches, and many tables of slow signals are shorter than
that one: with half an hour to two hours of the same testbed learned instead of 48, those rules marked
nearly every normal stretch. Two more recordings were used for tuning: the shorter stretches
of the testbed, and real oil wells ([3W](https://doi.org/10.6084/m9.figshare.29205836), the wells with
odd numbers only). Three rules came out of it:

- The fewer windows were learned, the farther beyond usual a change must lie. What a slow signal does
  in an hour says little about what it does in a day.
- A setting or switch that never moved while usual is not judged when it moves. The table says when it
  first moved instead.
- Angles other than `relation` and `moves` count only far beyond usual, or for a sensor that the others
  never predicted. A change that is over is no longer listed.

On data that are all used for tuning:

| | before | now |
|---|---|---|
| HAI 23.05: attacks marked | 32 of 52 | 32 of 52 |
| HAI 23.05: normal stretches marked | 11 of 51 | 6 of 51 |
| HAI 23.05: first sensor listed had begun within 60 seconds of the attack | 20 of 52 | 25 of 52 |
| HAI 23.05: changed value among the first three sensors | 21 of 34 | 22 of 34 |
| HAI 22.04: attacks marked | 47 of 58 | 51 of 58 |
| HAI 22.04: normal stretches marked | 3 of 55 | 0 of 55 |
| HAI 22.04: first sensor listed had begun within 60 seconds of the attack | 42 of 58 | 50 of 58 |
| oil wells: events marked | 19 of 26 | 16 of 26 |
| oil wells: normal stretches marked | 10 of 26 | 2 of 26 |
| real turbine faults, a sensor of the faulty part among the first three | 11 of 36 | 11 of 36 |
| normal turbine records with a mark | 13 of 50 | 8 of 50 |
| air leaks marked within 12 hours before, or during | 2 of 4 | 2 of 4 |
| normal weeks of the compressor with a mark | 3 of 21 | 1 of 21 |

**6. A batch distillation column**
([Zenodo 22250958](https://doi.org/10.5281/zenodo.22250958)), a real machine in a laboratory that no
rule had been tuned on. In 37 runs a disturbance is recorded 20 minutes or more after the start. The
first 70% of the time before it was learned as usual. The normal stretches are the same runs until two
minutes before the disturbance, and 35 runs without any. Four runs of another mixture had been opened
before, to check the format, and are not counted.

| | line | result |
|---|---|---|
| disturbances marked | 70% | 30 of 37 (81%) |
| normal stretches marked | at most 10% | 34 of 72 (47%) |
| first sensor listed had begun within 2 minutes of the disturbance | 60% | 19 of 37 (51%) |
| a sensor or device named in the log among the first three | 50%, and no fewer than either simple order | 14 of 28 (50%); by the change in mean 14, in standard deviation 12 |

The first two rows are one line. It also asked for a gap between the two shares no smaller than that of
any simple rule, which was missed as well: 34 points, against 54 for the best of them.

| rule | disturbances | normal stretches |
|---|---|---|
| mean, 3 times | 37 of 37 | 67 of 72 |
| mean, 5 times | 31 of 37 | 39 of 72 |
| standard deviation, 3 times | 26 of 37 | 12 of 72 |
| standard deviation, 5 times | 19 of 37 | 3 of 72 |

What was found when looking for the reasons afterwards:

- The temperatures of the column come first in most of the 34. In a batch the mixture and the
  temperatures change from the start to the end, so the later part of a run is new to a scan that has
  learned only the earlier part.
- `earlier_runs` came out of this. With one more normal run of the same mixture learned, the one with
  the nearest operating point, and the rules unchanged, 27 of the 37 disturbances and 4 of the 72
  normal stretches are marked, the first sensor had begun within 2 minutes in 23 of the 37, and a
  named sensor or device is among the first three in 17 of 28. All lines would be reached, but this
  was tried after seeing the result.
- More runs are not better when they were made under other conditions. With two more, and the first
  quarter of the current one, 23 of the 37 are marked; with three, 16.
- The beginning of the current run is needed too: with the earlier run alone, 57 of the 72 normal
  stretches are marked, because no two runs have quite the same levels.
- In the oil wells, which run without a break, a normal stretch from another time does not help. In 21
  events of the odd wells, 11 are marked without it and 9 with it.
- The warning about sensors that have hardly gone up and down appears for 59 of the 72 normal stretches
  here and for 5 of the 26 in the odd oil wells. It tells that little was seen, not whether a mark is
  false: here, 25 of those 59 were marked, and 9 of the 13 without a warning.

**7. Oil wells at sea** ([3W](https://doi.org/10.6084/m9.figshare.29205836), version 2.0.0): pressures,
temperatures and valves, once a second, with the time at which experts saw something undesirable begin.
Wells with odd numbers had been used for tuning. The 14 with even numbers and at least an hour of normal
operation before such a time were judged. Up to six hours before it were taken and the first 70% learned
as usual; the scan ended 10 minutes after it, or 5 minutes before it for the normal stretches. The
wells run without a break, so no earlier runs were learned: `earlier_runs` has not been judged.

| | line | result |
|---|---|---|
| events marked, without the slow ones | 70% | 18 of 32 (56%) |
| normal stretches marked | at most 10% | 6 of 60 (10%) |
| gap between the two shares, in points | no smaller than that of any simple rule | 46, against 39 for the best of them |
| first sensor listed had begun between 2 minutes before the event and 10 after | 60% | 12 of 32 (38%) |

The first three rows are one line.

| rule | events | normal stretches |
|---|---|---|
| mean, 3 times | 27 of 32 | 38 of 60 |
| mean, 5 times | 19 of 32 | 12 of 60 |
| standard deviation, 3 times | 17 of 32 | 13 of 60 |
| standard deviation, 5 times | 14 of 32 | 7 of 60 |

- Salt deposits in the production choke build up over days, and none of 7 had been marked in the odd
  wells. It was decided beforehand to count them apart: 4 of 28 are marked. Their normal stretches are
  among the 60.
- Of the 60, 18 come from one well, where nothing was marked. Without that well, 6 of 42 are marked
  (14%), which is above the line.
- Of the 18 marks, 6 had begun 16 to 80 minutes before the event. That is no early warning: in 4 of the
  6 the normal stretch of the same recording is marked too, with the same sensor first.
- In the 14 events without a mark, the mean of the sensor that moved most was 0.2 to 5.5 times its usual
  standard deviation away in the first 10 minutes, not counting a pressure that had never moved before.
  That was too little for TINGE, but the rule "mean, 3 times" marks 9 of the 14. After an hour,
  TINGE marks 4 of them.

The same comparison with the four simple rules was made in judgements 4 to 7. The gap of TINGE was
the larger one in three of them, and the smaller one in the distillation column.

## Dates, colour and sensors that change together, since 0.1.1

Since version 0.1.1 a change is dated to where it first showed, the figures colour every sensor that stays
outside its usual, and in slow signals the sensors that left usual together with one that changed are listed
after it. What counts as a change was not altered, so the shares of marked cases above are the same. This was
measured on the data that had been used before (the distillation column with one earlier normal run, the odd
oil wells, HAI 22.04, the seven months of the compressor and the three wind farms). It is no judgement.

| | events, before | since 0.1.1 | normal stretches, before | since 0.1.1 |
|---|---|---|---|---|
| cases marked | 110 of 170 | 110 of 170 | 19 of 224 | 19 of 224 |
| sensors listed per case, on average | 4.7 | 7.6 | 0.2 | 0.5 |
| share of all signals after usual that is coloured, on average | 3.0% | 5.1% | 0.7% | 1.6% |
| beginning of the first sensor listed, off by (median), distillation | 35 s | 11 s | | |
| the same, oil wells | 76 s | 70 s | | |
| HAI 22.04: changed value among the first three sensors | 36 of 51 | 35 of 51 | | |

So a normal stretch that is marked by mistake now lists more sensors than before, and a sensor listed with
another is no evidence of its own. Colour alone says little: it appears somewhere in 119 of the 224 normal
stretches.

## Measured beside another method, not a judgement

A different way of finding changes was judged in December 2026 on two sets of data whose readings had
not been looked at, apart from two lines to check the format, and did not pass. The present rules of
TINGE were run on the same cases, together with simple methods, to compare. **This is not a
pass**: no lines had been set for TINGE beforehand. The settings, such as the length of a record,
had been fixed on other data. The two sets are:

- **District heating** ([PreDist](https://doi.org/10.5281/zenodo.19496480), CC BY 4.0): hourly readings
  of substations in buildings. The 7 days up to the report of 54 faults, and 65 normal stretches as
  long. A possible beginning is known for 20 of the faults, and it lies before the report in all 20.
- **Hard disks** ([Backblaze](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data),
  first half of 2026): daily readings that a disk gives about itself. The last 14 days before the
  failure of 348 disks, and as many days of 389 disks that kept running.

A case counts as marked when marks stand in at least about a quarter of these days. The AUC is how
often a case with a fault gets a higher value than a normal one; 0.5 is chance.

| | heating, faults | normal | AUC (95% interval) | disks, failures | normal | AUC (95% interval) |
|---|---|---|---|---|---|---|
| TINGE | 8 of 54 | 0 of 65 | 0.66 (0.56 to 0.76) | 104 of 348 | 25 of 389 | 0.66 (0.62 to 0.70) |
| shift of the mean | 26 of 54 | 25 of 65 | 0.57 (0.47 to 0.66) | 347 of 348 | 388 of 389 | 0.74 (0.71 to 0.78) |
| MEWMA control chart | 19 of 54 | 15 of 65 | 0.60 (0.50 to 0.71) | 344 of 348 | 378 of 389 | 0.75 (0.71 to 0.79) |
| PCA | 11 of 54 | 7 of 65 | 0.53 (0.42 to 0.65) | 294 of 348 | 228 of 389 | 0.74 (0.70 to 0.77) |

- TINGE was silent in most cases with a fault: 46 of the 54 in heating, 244 of the 348 disks.
- About half of these cases were chosen because something failed, so the share of marks that are right
  cannot be read from the table. If 1 in 100 disks failed in such two weeks, about 4 or 5 of 100 marked
  disks would be failing ones.
- On the disks the other three put the failures in a better order, but with their own limits they mark
  most of the healthy disks too.
- How long before a fault marks appear was not studied. With the last 3 days before the report hidden,
  6 of the 54 and 0 of the 65 in heating are marked, and the AUC is 0.60 (0.51 to 0.71). Of the
  20 faults with a known possible beginning, 6 had possibly begun by then; of the other 34 it is not
  known.
