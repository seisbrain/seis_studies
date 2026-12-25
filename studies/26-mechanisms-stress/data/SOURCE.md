# Data

Everything here is made by the scripts; nothing is downloaded, and no real earthquake or station is in it.

- `records-<draw>.npz` (`scripts/01_records.py`): the ground velocity of the 20 largest events of a draw at 12 stations (event, station, component Z, N, E, time), with noise, 8 samples a second from 520 s before the origin time, as ISOLA needs 512 s before the origin time that the user has where it measures the noise (`covariance="noise"`). The seismograms are by the original hspec96 of Computer Programs in Seismology 3.30 (MIT licence), as seis vendors it. The noise follows the noise models of Peterson (1993), as ObsPy has them.

The events, their mechanisms, the polarities and the S/P ratios are made anew in each run from the seed in `scripts/case.py` (`scripts/truth.py`), and not kept. The rays come from `scripts/rays.py`, which has the exact formulas for flat layers.

Checks (`results/check.json`, `results/first_motions.csv`); the study stops if one fails:

- The first motions of hspec96's seismograms have the sign that the rays give, for the 20 largest events of the first draw at 12 stations, wherever P has more than a tenth of its largest size.
- In a whole space, the displacement made from hspec96's traces is within 3 % of the exact one, in the band of the moment tensors.
- Runs twice as long give the same traces within 3 %, at 5 and 13 km depth.
- In the band of the moment tensors the traces are within 3 % of those of seis's hspec96, whose errors at low frequencies are repaired (`scripts/10_low_frequencies.py`, `results/low_frequencies.csv`).
