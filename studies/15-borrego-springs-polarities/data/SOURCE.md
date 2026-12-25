# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/borrego-polarity/`: Borrego Springs 2016: first motions and mechanisms

Fetched on 2026-12-17 by `scripts/fetch_borrego_polarity.py`. The request summary is in `data/borrego-polarity/fetch_log.json`.

- `sc2016_hash_ABCD_so.focmec.scedc`: the SCSN 2016 HASH mechanism catalog, from https://scedc.caltech.edu/ftp/catalogs/hauksson/Socal_focal/.
- `selected_mechanisms.txt`: its 37 lines from 2016-06-10T08:00 to 2016-06-13T00:00 within 15 km of 33.43° N, 116.44° W, quality A or B, M ≥ 1.5 and at least 15 P polarities.
- From the SCEDC FDSN web services (`https://service.scedc.caltech.edu/fdsnws`):
  - `events.xml`: the 37 events with 4,118 picks of the network (QuakeML), 1,095 of the 2,324 P picks by its automatic picker and 1,229 reviewed by an analyst;
  - `waveforms.mseed`: the vertical channels of the P-picked instruments (three of 142 have no records), from 10 s before to 30 s after each origin: 2,344 traces on 139 channels;
  - `stations.xml`: StationXML with responses for those channels.

Reference: Yang, W., Hauksson, E., & Shearer, P. M. (2012), BSSA 102(3), 1179–1194, doi:10.1785/0120110311 (the method of the SCSN mechanism catalog).

Terms: SCEDC data are open, with acknowledgement: cite SCEDC (doi:10.7909/C3WD3XH1) and SCSN, CI (doi:10.7914/SN/CI); cite Yang, Hauksson & Shearer (2012) for the mechanisms.

## `data/hash/`: HASH v1.2 examples

Downloaded by `scripts/fetch_examples.sh` from seis's vendored HASH v1.2 distribution (`vendor/hash` of https://github.com/seisbrain/seis at commit `12fec0c`): the phase files `north1.phase`, `north2.phase`, `north4.phase`, `north5.simul`, amplitudes `north3.amp` and station corrections `north3.statcor`, the station files `scsn.stations`, `scsn.stations_5char` and polarity reversals `scsn.reverse`, HASH's five example velocity models (`vz.socal`, the southern California model, and `vz.lab1`, `vz.north`, `vz.sgm1`, `vz.vb1`), the original's control files `example1.inp` to `example3.inp` and outputs `example1.out` to `example3.out`, and the manual `HASH_manual_v1.2.pdf`.

Reference: Hardebeck, J. L., & Shearer, P. M. (2002), BSSA 92(6), 2264–2276, doi:10.1785/0120010200; Hardebeck & Shearer (2003), BSSA 93(6), 2434–2444, doi:10.1785/0120020236.

Terms: HASH is a US Government work in the public domain.
