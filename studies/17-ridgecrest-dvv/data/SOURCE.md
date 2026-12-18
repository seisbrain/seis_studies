# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/ridgecrest-dvv/`: CI.CLC and CI.SRT around the 2019 Ridgecrest mainshocks

Fetched on 2026-12-17 by `scripts/fetch_ridgecrest_dvv.py` from the SCEDC FDSN web services (`https://service.scedc.caltech.edu/fdsnws`). The request summary is in `data/ridgecrest-dvv/fetch_log.json`.

- `CI.CLC/` and `CI.SRT/`: day files of BHE, BHN and BHZ (40 Hz counts), 2019-06-26 to 2019-08-01. SRT: all 37 days. CLC: 33 days; SCEDC had no data for 07-12, 07-13, 07-14 and 08-01, and some days are partial.
- `stations.xml`: StationXML with responses.
- `mainshocks.xml`: the SCSN Mw 6.4 (38443183, 2019-07-04) and Mw 7.1 (38457511, 2019-07-06) as QuakeML.

Reference: Boschelli, J., Moschetti, M. P., & Sens-Schönfelder, C. (2021), JGR Solid Earth 126(4), e2020JB021465, doi:10.1029/2020JB021465.

Terms: SCEDC data are open, with acknowledgement: cite SCEDC (doi:10.7909/C3WD3XH1) and SCSN, CI (doi:10.7914/SN/CI).
