# Data

Everything here is made by the scripts; nothing is downloaded, and no real earthquake or station is in it.

- `picks/judged-<draw>.xml`, `picks/delays-<draw>.xml` (`scripts/02_picks.py`): QuakeML files with the P and S picks of the events that are judged, and of the others from which station delays are measured. Written by ObsPy.
- `flat_times.csv` (`scripts/01_travel_times.py`): travel times through the rock alone, for the baseline.

The travel times are those of rays through the structure in `scripts/case.py`. [ttcrpy](https://github.com/groupeLIAMG/ttcrpy) 1.6.0 (GPL-3.0), which is installed from PyPI and not part of this repository, gives the rays on grids of 2 km and 1 km; `scripts/raytimes.py` then moves each, and the straight line, to its path of least time and keeps the least of the three. Checks, each on 1,600 times, the last two for each wave (`results/solver_check.json`); the scripts stop if one of the first two is off by more than 5 ms:

| Check | Largest difference |
|---|---|
| Against the exact time, in another rock, whose velocity grows evenly with depth | 0.26 ms |
| Against rays from a grid of half the spacing | 0.08 ms (P), 0.73 ms (S) |
| Against rays that start from a straight line | 0.15 ms (P), 0.89 ms (S) |
