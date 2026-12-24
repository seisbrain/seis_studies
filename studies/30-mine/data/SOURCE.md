# Data

Everything here is made by the scripts; nothing is downloaded, and no real mine, event or station is in it.

- `picks.parquet` (`scripts/04_picks.py`): the P and S picks of each draw, with the panel in the ground and without it.
- `locations.parquet` (`scripts/06_locate.py`): every location of every run.
- `waves/*.npz` (`scripts/02_simulate.py`): the motion of the ground in a section through the middle of the panel, by the original SPECFEM2D 8.1.0 (GPL-3.0-or-later), built from its public source by seis's `scripts/build_reference.sh`. Two runs are by seis's version of it: one for the comparison, and the check with the smallest elements.

The travel times are those of `scripts/rays.py`, written for this study. `scripts/03_check_times.py` compares them with the first waves of SPECFEM2D (`results/ray_check_summary.csv`).
