# Data

Everything here is made by the scripts; nothing is downloaded, and no real earthquake or station is in it.

- `picks/<earth>-<draw>.csv` (`scripts/02_picks.py`): the P and S picks of all events, those the models are found from and those that are only located, with the columns that seis's guide asks for. `<earth>` is `layers` or `3d`. `<earth>-random-<draw>.csv` has the same picks with their random errors alone, none wrong or late, for the comparison with the original program.
- `hypocentres.parquet`, `fit.parquet` (`scripts/04_invert.py`): the events that went into each model, before and after, and the residuals of their picks. The original program (`scripts/40_velest.py`) gets its input from them.

The travel times are made without seis, in two earths:

- **3D:** the structure in `scripts/case.py`, which is that of [study 20](https://seisbrain.github.io/seis_studies/studies/20-wrong-velocity-model/). [ttcrpy](https://github.com/groupeLIAMG/ttcrpy) 1.6.0 (GPL-3.0), which is installed from PyPI and not part of this repository, gives the rays on grids of 2 km and 1 km; `scripts/raytimes.py`, also from study 20, then moves each, and the straight line, to its path of least time and keeps the least of the three.
- **Layers:** the mean velocities of that structure in five layers. `scripts/layertimes.py` has the formulas of the direct wave and of the head waves.

Checks on 2,880 times of each wave (`results/solver_check.json`), 5 ms allowed:

| Check | Largest difference |
|---|---|
| Rays, against the exact time in rock whose velocity grows evenly with depth | 0.27 ms |
| Rays, against those from a grid of half the spacing | 0.17 ms (P), 0.74 ms (S) |
| Rays, against those that start from a straight line | 2.1 ms (P), 1.6 ms (S) |
| Formulas for layers, against ttcrpy's shortest paths through cells of 100 m, for one station | 1.3 ms (P), 2.3 ms (S) |
