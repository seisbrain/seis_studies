# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/magna-relocation/`: The first 48 hours of the 2020 Mw 5.7 Magna, Utah, sequence

Fetched on 2026-12-17 by `scripts/fetch_magna_relocation.py`. The request summary is in `data/magna-relocation/fetch_log.json`.

- `magna.zip`, unpacked into `pang2020/` (`magna.txt`, 5,739 relocated events, and `README`): the high-resolution catalog of Pang et al. (2020) from the ISC Seismological Dataset Repository (https://download.isc.ac.uk/datarepository/magna.zip, doi:10.31905/9IE6PAF2).
- USGS ComCat:
  - `comcat_events.geojson`: 123 events from 2020-03-18T13:00 to 2020-03-20T13:10 in 40.6–40.9° N, 112.25–111.9° W, M ≥ 2.0;
  - `events.xml`: the UUSS phase data (analyst picks) of 121 of them, 3,981 picks; ComCat refused the detail of uu60020269 (HTTP 409), and us60008hsi has no UUSS picks;
  - `mainshock_uu60363602.geojson`: the mainshock's detail, with its moment tensors.
- EarthScope FDSN web services (`https://service.iris.edu/fdsnws`):
  - `stations.xml`: StationXML with responses for UU stations within 0.8° of 40.75° N, 112.08° W (118 stations);
  - `waveforms.mseed`: every component of each picked UU instrument from 10 s before to 40 s after each origin: 6,494 traces.

Reference: Pang, G., Koper, K. D., Mesimeri, M., Pankow, K. L., Baker, B., Farrell, J., et al. (2020), GRL 47(18), e2020GL089798, doi:10.1029/2020GL089798.

Terms: the ISC Seismological Dataset Repository's page for the catalog (doi:10.31905/9IE6PAF2, checked 2026-12-18) names no licence and gives a citation to use; the repository describes its datasets as submitted to be openly available to the scientific community. The study cites Pang et al. (2020) and the DOI, and repeats Pang's positions only for the 121 events it compares (`results/catalogs.csv`); ComCat products are US Government works in the public domain; UU data (University of Utah Seismograph Stations, doi:10.7914/SN/UU) are open, with acknowledgement.
