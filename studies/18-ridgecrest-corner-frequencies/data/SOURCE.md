# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-19 by the same scripts.

## `data/ridgecrest-source/`: Two co-located M3 Ridgecrest aftershocks

Fetched on 2026-12-19 by `scripts/fetch_ridgecrest_source.py` from the SCEDC FDSN web services (`https://service.scedc.caltech.edu/fdsnws`). The request summary is in `data/ridgecrest-source/fetch_log.json`.

- `events.xml`: SCSN events 38471103 (2019-07-07T03:23:26.66, Ml 3.3, 113 picks) and 38483215 (2019-07-08T05:02:10.41, Ml 3.02, 111 picks), QuakeML with the network's picks (some by analysts, some automatic) and arrivals.
- `stations.xml`: StationXML with responses for the 16 stations of Shearer et al. (2024): CI CCA, CCC, CGO, CLC, CWC, DAW, DTP, ISA, JRC2, LRL, SRT, TEH (HH) and PB B916, B917, B918, B921 (EH).
- `waveforms.mseed`: three components at those stations, 60 s before to 120 s after each origin: 96 traces on 48 channels.

Reference: Shearer, P. M., et al. (2024), BSSA 115(3), 777–791, doi:10.1785/0120240134; Abercrombie, R. E., et al. (2025), BSSA 115(3), 734–759, doi:10.1785/0120240158.

Terms: SCEDC data are open, with acknowledgement: cite SCEDC (doi:10.7909/C3WD3XH1) and the networks: SCSN, CI (doi:10.7914/SN/CI); PB, the Plate Boundary Observatory borehole network (EarthScope).
