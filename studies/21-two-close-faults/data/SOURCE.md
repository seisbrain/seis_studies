# Data

Everything here is made by the scripts; nothing is downloaded, and no real earthquake or station is in it.

- `picks-<draw>.xml` (`scripts/02_picks.py`): QuakeML files with the P and S picks of the events. Written by ObsPy.
- `delays-<draw>.csv` (the same script): what correlating the records of two events would give: the arrival at the first less that at the second, and a coefficient. They are drawn, not measured on seismograms.
- `flat_times.csv` (`scripts/01_travel_times.py`): travel times through the rock alone, for the baseline.

The travel times are those of rays through the structure in `scripts/case.py`. [ttcrpy](https://github.com/groupeLIAMG/ttcrpy) 1.6.0 (GPL-3.0), which is installed from PyPI and not part of this repository, gives the rays on grids of 2 km and 1 km; `scripts/raytimes.py` then moves each, and the straight line, to its path of least time and keeps the least of the three. The checks are in `results/solver_check.json`.
