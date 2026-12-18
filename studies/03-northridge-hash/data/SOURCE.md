# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/hash/`: HASH v1.2 examples

Downloaded by `scripts/fetch_examples.sh` from seis's vendored HASH v1.2 distribution (`vendor/hash` of https://github.com/seisbrain/seis at commit `bbe14a0`): the phase files `north1.phase`, `north2.phase`, `north4.phase`, `north5.simul`, amplitudes `north3.amp` and station corrections `north3.statcor`, the station files `scsn.stations`, `scsn.stations_5char` and polarity reversals `scsn.reverse`, HASH's five example velocity models (`vz.socal`, the southern California model, and `vz.lab1`, `vz.north`, `vz.sgm1`, `vz.vb1`), the original's control files `example1.inp` to `example3.inp` and outputs `example1.out` to `example3.out`, and the manual `HASH_manual_v1.2.pdf`.

Reference: Hardebeck, J. L., & Shearer, P. M. (2002), BSSA 92(6), 2264–2276, doi:10.1785/0120010200; Hardebeck & Shearer (2003), BSSA 93(6), 2434–2444, doi:10.1785/0120020236.

Terms: HASH is a US Government work in the public domain.
