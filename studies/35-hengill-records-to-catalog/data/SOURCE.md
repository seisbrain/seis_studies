# Data sources

Fetched on 24 December 2026, one request at a time, with pauses and a generic user agent; `scripts/01_fetch.py` gets the same files again. Downloads are kept as received in `data/`, which is never committed and never executed; Python reads it with `-I`. `scripts/requests/files.txt` has a checksum for each file, and the script names those that come out different.

| File | From | Notes |
|---|---|---|
| `records/<day>/<network>.<station>.mseed` | https://eida.ethz.ch/fdsnws/dataselect/1/ | all high-gain seismometer channels (HH and EH) of 9 February 2020 and 23 July 2019, 0 to 24 h: every station of the networks 2C and OR and eight of VI (`scripts/case.py`). 4.2 GB. An empty file means that the archive has nothing |
| `stations.xml` | https://eida.ethz.ch/fdsnws/station/1/ | places and responses |
| `catalogs/<day>/ISOR_manual.xml` | http://coseismiq.ethz.ch:8080/fdsnws/event/1/ | the operator's events with their picks |
| `catalogs/<day>/SED_auto_*.text` | the same service | the published automatic catalog: low, high and highest quality (relocated) |
| `model_events/<start>.xml` | the same service | the operator's events of magnitude 1.5 and more from December 2018 to July 2020, with their picks, for the velocity model |
| `figshare/catalogue_manual.csv` | https://doi.org/10.6084/m9.figshare.19217127 | the operator's catalog as published with the paper |

How the two days were chosen: `index.qmd`, section 1. An empty reply came for MOS29, SKO28 and STEKK on both days, and for THJ07 and VAL41 on 9 February 2020.

## Terms and acknowledgements

- **The catalogs** are published by Grigoli, F., Clinton, J. F., Diehl, T., and others (2022), Monitoring microseismicity of the Hengill Geothermal Field in Iceland, Scientific Data 9, 220, doi:10.1038/s41597-022-01339-w (CC BY 4.0). On figshare they are under CC0: the operator's (doi:10.6084/m9.figshare.19217127) and the relocated automatic one (doi:10.6084/m9.figshare.19217130). The figure of the places uses the first.
- **The operator's picks** are only in the event service of the project, which names no licence. So none is in this repository, and no result for a single pick or a single station: `results/` has counts and shares over all events of a day, or medians over many.
- **The velocity models** in `scripts/others.py` are from two papers under CC BY 4.0: the authors' from Table 2 of Grigoli and others, the two start models from Růžek, B., Doubravová, J., and Horálek, J. (2023), Supervision of seismic velocity models of the Reykjanes Peninsula Rift, SW Iceland, EGUsphere, doi:10.5194/egusphere-2023-2465.
- **The records.** The pages of the networks' DOIs name no licence, so none of them is here either, and no single event that this study found in them: only counts, shares, medians, and how far two programs differ. Please cite them:
  - 2C: Obermann, A., Ágústsdóttir, T., and Swiss Seismological Service (SED) at ETH Zurich (2018), COSEISMIQ, doi:10.12686/sed/networks/2c
  - OR: Reykjavík Energy (2016), doi:10.7914/SN/OR
  - VI: Icelandic Meteorological Office (1992), Icelandic National Digital Seismograph Network, doi:10.7914/zkjm-tj71
