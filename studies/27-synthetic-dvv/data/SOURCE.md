# Data

Everything here is made by the scripts; nothing is downloaded, and no real place or record is in it.

- `waves/<station>_<top>_<everywhere>.npy` (`scripts/01_waves.py`): how a push down at a station moves 191 places on the surface, for the ground as it is, with other velocities in the top 200 m, and with other velocities everywhere (the two numbers are the changes, as fractions). They come from [SPECFEM2D](https://github.com/SPECFEM/specfem2d) 8.1.0 (GPL-3.0), the full wavefield in a vertical section, without damping. By reciprocity they are also how a push at each of these places moves the station.
- `stacks/` (`scripts/04_correlations.py`): the correlations that the sources give without any noise of chance (`*.npy`, no step of seis), and those of each day, as seis made them (`*.pkl`). The records themselves are drawn, correlated and dropped, a day at a time (`scripts/noise.py`).
- `measured.parquet`, `year.parquet`, `warnings.csv`: dv/v of each day, pair and method, and what seis warned of.
