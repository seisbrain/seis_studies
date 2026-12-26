# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/lahabra-pipeline/`: The 2014 M5.1 La Habra sequence, first four hours

Fetched on 2026-12-17 by `scripts/fetch_lahabra_pipeline.py` and `scripts/fetch_lahabra_pipeline_hn.py`. The request summary is in `data/lahabra-pipeline/fetch_log.json`.

- From the SCEDC FDSN web services (`https://service.scedc.caltech.edu/fdsnws`), for 2014-03-29T03:00 to 07:00 in 33.82–34.02° N, 118.04–117.84° W:
  - `scsn_events.xml`: 61 SCSN events with 4,039 picks of the network (QuakeML);
  - `waveforms.mseed`: continuous HH records of the 16 CI stations with the most P picks (OLI, RHC2, PSR, SRN, WLT, CHF, BFS, PLS, TA2, MWC, BRE, LPC, RUS, PASC, STG, RVR): 51 traces;
  - `stations.xml`: StationXML with responses;
  - `waveforms_hn_mainshock.mseed` and `stations_hn.xml`: HN strong-motion records of the same stations from 04:08:40 to 04:12:00 (the M5.1 mainshock at 04:09:42): 51 traces.
- `mainshock_ci15481673.geojson`: the ComCat event page of the mainshock (CI 15481673).
- From the SCEDC catalog archive (https://scedc.caltech.edu/ftp/catalogs/hauksson/):
  - `relocated_lahabra.gc`: the 210 lines of the Hauksson, Yang & Shearer relocated catalog (`Socal_DD/sc_1981_2025_1d_3d_gc_soda_noqb_10_1_SCSN.gc`) from March and April 2014 in the box;
  - `NOTES_hys_1981_2022_rev_A.pdf`: the catalog's notes;
  - `sc2014_hash_ABCD_so.focmec.scedc`: the SCSN 2014 HASH mechanism catalog.

References: Hauksson, E., Yang, W., & Shearer, P. M. (2012), BSSA 102(5), 2239–2244, doi:10.1785/0120120010; Yang, W., Hauksson, E., & Shearer, P. M. (2012), BSSA 102(3), 1179–1194, doi:10.1785/0120110311.

Terms: SCEDC data are open, with acknowledgement: cite SCEDC (doi:10.7909/C3WD3XH1) and SCSN, CI (doi:10.7914/SN/CI). ComCat products are US Government works in the public domain.

## `data/hash/`: HASH v1.2 examples

Downloaded by `scripts/fetch_examples.sh` from seis's vendored HASH v1.2 distribution (`vendor/hash` of https://github.com/seisbrain/seis at commit `12fec0c`): the phase files `north1.phase`, `north2.phase`, `north4.phase`, `north5.simul`, amplitudes `north3.amp` and station corrections `north3.statcor`, the station files `scsn.stations`, `scsn.stations_5char` and polarity reversals `scsn.reverse`, HASH's five example velocity models (`vz.socal`, the southern California model, and `vz.lab1`, `vz.north`, `vz.sgm1`, `vz.vb1`), the original's control files `example1.inp` to `example3.inp` and outputs `example1.out` to `example3.out`, and the manual `HASH_manual_v1.2.pdf`.

Reference: Hardebeck, J. L., & Shearer, P. M. (2002), BSSA 92(6), 2264–2276, doi:10.1785/0120010200; Hardebeck & Shearer (2003), BSSA 93(6), 2434–2444, doi:10.1785/0120020236.

Terms: HASH is a US Government work in the public domain.

## `data/seisbench/`: SeisBench model cache

Filled by `scripts/fetch_seisbench.py` with SeisBench 0.13.0 itself (`seisbench.models.PhaseNet.from_pretrained("original")` and `EQTransformer.from_pretrained("original")` with `SEISBENCH_CACHE_ROOT` set to `data/seisbench`), from SeisBench's model repository.

- PhaseNet `original`, weights version 2: Zhu & Beroza (2019), GJI 216(1), 261–273, doi:10.1093/gji/ggy423.
- EQTransformer `original`, weights version 3: Mousavi et al. (2020), Nat. Commun. 11, 3952, doi:10.1038/s41467-020-17591-w.

Terms: both models were originally published under the MIT License, as their SeisBench metadata (the `docstring` of each `original.json.*`) states, and are distributed through SeisBench (Woollam et al. 2022, SRL 93(3), 1695–1709, doi:10.1785/0220210324).
