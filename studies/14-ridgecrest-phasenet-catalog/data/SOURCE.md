# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/ridgecrest-ml/`: One busy hour of the 2019 Ridgecrest sequence

Fetched on 2026-12-17 by `scripts/fetch_ridgecrest_ml.py`. The request summary is in `data/ridgecrest-ml/fetch_log.json`.

- OSF project of Zhu et al. (2022), doi:10.17605/OSF.IO/3GP72:
  - `osf/stations.csv` (https://osf.io/download/km97w/) and `osf/catalog_gamma.csv` (https://osf.io/download/945dq/), whole;
  - `osf/picks_gamma_window.csv`: the 11,863 PhaseNet picks of `picks_gamma.csv` (https://osf.io/download/gwxtn/, 136 MB, streamed) between 2019-07-07T23:55 and 2019-07-08T01:05.
- SCEDC FDSN (`https://service.scedc.caltech.edu/fdsnws`):
  - `waveforms.mseed`: continuous records 2019-07-07T23:55 to 2019-07-08T01:05 at the 17 OSF station codes, one instrument each (HH, else EH, else HN): 43 traces at 16 stations; Q0072 (HN only) returned no data;
  - `stations.xml`: StationXML with responses;
  - `scsn_catalog.xml`: SCSN events 2019-07-08T00:00 to 01:00 within 1° of 35.705° N, 117.504° W, with the network's picks (some by analysts, most automatic).

Reference: Zhu, W., McBrearty, I. W., Mousavi, S. M., Ellsworth, W. L., & Beroza, G. C. (2022), JGR Solid Earth 127(5), e2021JB023249, doi:10.1029/2021JB023249.

Terms: SCEDC data are open, with acknowledgement: cite SCEDC (doi:10.7909/C3WD3XH1) and SCSN, CI (doi:10.7914/SN/CI). The OSF files are those of Zhu et al. (2022). The OSF project sets no licence (its `node_license` is empty in the OSF API, checked 2026-12-18), so the files are read locally and not redistributed; the study cites the paper and the project, and commits only the origins of the 189 GaMMA events in the scored hour, beside their matches (`results/GaMMA_matches.csv`).

## `data/hash/`: HASH v1.2 examples

Downloaded by `scripts/fetch_examples.sh` from seis's vendored HASH v1.2 distribution (`vendor/hash` of https://github.com/seisbrain/seis at commit `12fec0c`): the phase files `north1.phase`, `north2.phase`, `north4.phase`, `north5.simul`, amplitudes `north3.amp` and station corrections `north3.statcor`, the station files `scsn.stations`, `scsn.stations_5char` and polarity reversals `scsn.reverse`, HASH's five example velocity models (`vz.socal`, the southern California model, and `vz.lab1`, `vz.north`, `vz.sgm1`, `vz.vb1`), the original's control files `example1.inp` to `example3.inp` and outputs `example1.out` to `example3.out`, and the manual `HASH_manual_v1.2.pdf`.

Reference: Hardebeck, J. L., & Shearer, P. M. (2002), BSSA 92(6), 2264–2276, doi:10.1785/0120010200; Hardebeck & Shearer (2003), BSSA 93(6), 2434–2444, doi:10.1785/0120020236.

Terms: HASH is a US Government work in the public domain.

## `data/seisbench/`: SeisBench model cache

Filled by `scripts/fetch_seisbench.py` with SeisBench 0.13.0 itself (`seisbench.models.PhaseNet.from_pretrained("original")` and `EQTransformer.from_pretrained("original")` with `SEISBENCH_CACHE_ROOT` set to `data/seisbench`), from SeisBench's model repository.

- PhaseNet `original`, weights version 2: Zhu & Beroza (2019), GJI 216(1), 261–273, doi:10.1093/gji/ggy423.
- EQTransformer `original`, weights version 3: Mousavi et al. (2020), Nat. Commun. 11, 3952, doi:10.1038/s41467-020-17591-w.

Terms: both models were originally published under the MIT License, as their SeisBench metadata (the `docstring` of each `original.json.*`) states, and are distributed through SeisBench (Woollam et al. 2022, SRL 93(3), 1695–1709, doi:10.1785/0220210324).
