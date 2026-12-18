# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/fdsn/`: NCEDC: the 2023-10-18 M4.2

Fetched on 2026-12-17 by `scripts/fetch_fdsn.py` from the NCEDC FDSN web services:
- `event.xml`: NCSN event 73948665, 2023-10-18T16:29:14.99, M 4.24, QuakeML with 630 analyst picks and arrivals (the largest 2023 event with M 3.5–4.5 in 37.0–38.5° N, 122.5–121.0° W that has at least 20 picks).
- `waveforms.mseed`: HH?, EH? and HN? records from 30 s before to 90 s after the origin at the first 12 NC/BK stations with picks, in alphabetical order, that returned data: AASB, ADAM, ALVW, ATP, BAKR, BAYL, BCCR, BKS, BL88, BLUE, BONV, BOYR (69 traces).
- `stations.xml`: StationXML with responses for those channels.

Terms: NCEDC data are open, with acknowledgement: cite NCEDC (doi:10.7932/NCEDC) and the networks: NC (USGS Northern California Seismic Network, doi:10.7914/SN/NC) and BK (Berkeley Digital Seismic Network, doi:10.7932/BDSN).

## `data/hypodd/`: HypoDD examples 1 and 2, data files only

Downloaded by `scripts/fetch_examples.sh` from the HypoDD 2.1b repository (https://github.com/fwaldhauser/HypoDD, commit fb40407fb768cbdc23a11e27bc841f5d4a98abb7, `examples/example1` and `examples/example2`). Only the data, control and output files are fetched: `README`, `ph2dt.inp`, `hypoDD.inp` (and `.v1`), the phase files (`El16.pha`, `El16.arc`; `Calaveras.pha`, `Calaveras.arc`), `station.dat`, `event.dat`, `dt.ct`, `dt.cc`, `event.sel`, `station.sel`, `vel3D.dat` (example 1), and the original's `hypoDD.loc`, `.reloc`, `.res`, `.src`, `.sta`, `.log` and `ph2dt.log`. No code (the examples' `eqplot.m` is not fetched). seis's HypoDD is a clean-room implementation: its source is never read.

Reference: Waldhauser, F., & Ellsworth, W. L. (2000), BSSA 90(6), 1353–1368, doi:10.1785/0120000006; Waldhauser, F. (2001), hypoDD, USGS Open-File Report 01-113, doi:10.3133/ofr01113.

Terms: HypoDD carries no licence; its author asks that modified code not be redistributed. These are its unmodified example data, read locally; the files are not redistributed, but the layered velocity model of example 2's `hypoDD.inp` is repeated in `results/model.csv`.
