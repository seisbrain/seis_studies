# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-19 by the same scripts or from the same sources.

## `data/hypodd/`: HypoDD examples 1 and 2, data files only

Downloaded by `scripts/fetch_examples.sh` from the HypoDD 2.1b repository (https://github.com/fwaldhauser/HypoDD, commit fb40407fb768cbdc23a11e27bc841f5d4a98abb7, `examples/example1` and `examples/example2`). Only the data, control and output files are fetched: `README`, `ph2dt.inp`, `hypoDD.inp` (and `.v1`), the phase files (`El16.pha`, `El16.arc`; `Calaveras.pha`, `Calaveras.arc`), `station.dat`, `event.dat`, `dt.ct`, `dt.cc`, `event.sel`, `station.sel`, `vel3D.dat` (example 1), and the original's `hypoDD.loc`, `.reloc`, `.res`, `.src`, `.sta`, `.log` and `ph2dt.log`. No code (the examples' `eqplot.m` is not fetched). seis's HypoDD is a clean-room implementation: its source is never read.

Reference: Waldhauser, F., & Ellsworth, W. L. (2000), BSSA 90(6), 1353–1368, doi:10.1785/0120000006; Waldhauser, F. (2001), hypoDD, USGS Open-File Report 01-113, doi:10.3133/ofr01113.

Terms: HypoDD carries no licence; its author asks that modified code not be redistributed. These are its unmodified example data, read locally; the files are not redistributed, but the original's relocated positions from `hypoDD.reloc` are repeated, for comparison, in `results/Hayward.csv` and `results/Calaveras.csv`.
