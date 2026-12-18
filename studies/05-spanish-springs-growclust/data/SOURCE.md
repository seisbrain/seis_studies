# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/growclust/`: GrowClust example: the 2012 Spanish Springs swarm

Downloaded by `scripts/fetch_examples.sh` from https://github.com/dttrugman/GrowClust/archive/53226cf7662ab5bab5db87138d1ae63227d4ba63.tar.gz (the commit of 17 October 2024, the last change to `EXAMPLE/`); only `EXAMPLE/` is extracted, into `GrowClust/EXAMPLE`: `IN/` (event list, station list, velocity model, cross-correlation data), the control file `ssprings.inp` and the original's `OUT/`.

Reference: Trugman, D. T., & Shearer, P. M. (2017), SRL 88(2A), 379–391, doi:10.1785/0220160188.

Terms: GrowClust is distributed under the GNU General Public License v3.0.
