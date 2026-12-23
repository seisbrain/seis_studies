# Data

Everything here is made by the scripts; nothing is downloaded, and no real earthquake or station is in it.

- `picks/judged-<draw>.xml`, `picks/delays-<draw>.xml` (`scripts/02_picks.py`): QuakeML files with the P and S picks of the events that are judged, and of the others from which station delays are measured. Written by ObsPy.
- `flat_times.csv` (`scripts/01_travel_times.py`): travel times through the rock alone, for the baseline.

The travel times come from [ttcrpy](https://github.com/groupeLIAMG/ttcrpy) 1.6.0 (GPL-3.0), which is installed from PyPI and not part of this repository, and from the structure in `scripts/case.py`.
