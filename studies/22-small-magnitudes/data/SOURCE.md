# Data

Everything here is made by the scripts; nothing is downloaded, and no real earthquake or station is in it.

- `basis.npz` (`scripts/01_greens.py`): the ground's displacement at each station and depth for the basic sources, by the original hspec96 of Computer Programs in Seismology 3.30 (MIT licence), as seis vendors it.

`scripts/seismograms.py` makes the seismograms of an earthquake from them, checked against the exact ones of a whole space (`results/check.json`). The noise follows the noise models of Peterson (1993), as ObsPy has them. Records are made anew in each run and not kept.
