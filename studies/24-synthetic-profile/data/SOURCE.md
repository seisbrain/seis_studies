# Data

Everything here is made by the scripts; nothing is downloaded, and no real place or record is in it.

- `shots-<site>.npz`, `noise-<site>.npz` (`scripts/01_truth.py`): the vertical ground velocity at many distances from one vertical blow, for each of the two sites of `scripts/case.py`. They come from `hprep96`, `hspec96` and `hpulse96` of [Computer Programs in Seismology](https://github.com/rbherrmann/ComputerProgramsSeismology) 3.30 (MIT licence), which compute all waves of the layered ground, with damping. `scripts/waves.py` adds them up to shots and to hours of noise.
- `stacks.npz` (`scripts/03_measure.py`): the correlations of the first draw, for the second opinions.

The records at places between the computed distances (5 m apart) are interpolated. Compared with records computed at those places themselves, with the program's repeated sources twice as far apart, they are off by at most 0.8 and 1.2 % of the largest sample (`results/solver_check.json`; 3 % allowed).
