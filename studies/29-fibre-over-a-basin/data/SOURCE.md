# Data

Everything here is made by the scripts; nothing is downloaded, and no real place or record is in it.

- `motion/<ground>-<source>.npz` (`scripts/01_simulate.py`): the velocity of the ground along the cable, at places 2.5 m apart, for each ground and source of `scripts/case.py`. It comes from `seis.synthetic.specfem2d`. Those called `halved` and `wider` check the mesh and its edges; those called `original` are by [SPECFEM2D](https://github.com/SPECFEM/specfem2d) 8.1.0 (GPL-3.0-or-later) on the same meshes.
- `beside/<ground>.npz` (`scripts/40_oracles.py`): the motion of the blow at 2,075 m in the elements beside the places at the sides of elements.
- `observed/<ground>-<draw>.npz` (`scripts/02_observe.py`): what the user of the study has: strain rate along the cable and velocity at the stations, with noise, and the places of the channels as the user takes them.
- `places-<draw>.npz`: where the channels really are. Only the scripts that judge read it.
- `curves.csv`, `profiles.csv` (`scripts/05_measure.py`): every velocity picked and every layer found.
