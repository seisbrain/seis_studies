# Data sources (Green River trona district case study)

All data were fetched on 2026-12-17 (UTC) by the scripts in `../scripts/` or by the commands below, with a generic user agent (`Mozilla/5.0 (generic research client)` for the first ComCat and Crossref calls, `generic-research-client/1.0` for all others). No personal details were sent. Downloads are kept as received; each source has its own directory, and nothing in `data/` is executed. Python that reads these files ran with `-I`.

## Earthquake catalog and phase data (USGS ComCat; UUSS and NEIC contributions)

- Terms: USGS data are US Government works in the public domain; the UUSS contributions are those of the University of Utah Seismograph Stations (cite the UU network, doi:10.7914/SN/UU).
- `comcat_look/wide.csv`: `https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=1970-01-01&endtime=2026-12-17&minlatitude=41.0&maxlatitude=42.2&minlongitude=-110.6&maxlongitude=-109.0&orderby=time-asc` (278 events, all types; a first try with `eventtype=*` returned nothing).
- `comcat_look/d_uu80145291.json`, `pd_uu.xml`, `pd_us.xml`: one event's detail GeoJSON and its UU and US phase-data QuakeML, to see what the products hold.
- `comcat/comcat.csv`: the study box, `...&minlatitude=41.35&maxlatitude=41.85&minlongitude=-110.10&maxlongitude=-109.50` (127 events), by `scripts/01_download_catalog.sh`; `comcat/ids.txt` its ids.
- `comcat/detail/<id>.geojson`: `https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=<id>&format=geojson` for each of the 127 events (0.3 s apart).
- `comcat/phase_uu/<id>.xml`: the UU `phase-data` product QuakeML of the 121 UU events, from the URL in each detail file (`comcat/phase_uu_urls.txt`), by `scripts/02_download_phases.sh`.

## Stations and waveforms (EarthScope FDSN web services)

- Terms: EarthScope (formerly IRIS DMC) data services; data of networks UU (doi:10.7914/SN/UU), US (doi:10.7914/SN/US), IW (doi:10.7914/SN/IW), TA (doi:10.7914/SN/TA), IM, C0, RE, WY and others, each under its network's citation; open data.
- `stations/stations_look.txt`: `https://service.earthscope.org/fdsnws/station/1/query?latitude=41.6&longitude=-109.8&maxradius=3.0&level=station&format=text&starttime=1990-01-01&channel=HH?,BH?,EH?,HN?,EN?,SH?`.
- `stations/chan_2deg_2018.txt`: `...?latitude=41.6&longitude=-109.8&maxradius=2.0&level=channel&format=text&starttime=2018-08-16&endtime=2026-12-17&channel=HH?,BH?,EH?,HN?`.
- `stations/chan_1995-02-03.txt`, `chan_2000-01-30.txt`: `...?latitude=41.5&longitude=-109.78&maxradius=8&level=channel&format=text&starttime=<day>T15:00:00&endtime=<day>T15:30:00&channel=BH?,HH?,EH?,SH?`.
- `stations/picks/stations_picks.xml`: POST of `scripts/requests/post_picks.txt` (level=response; every network and station with a UUSS pick) to `https://service.earthscope.org/fdsnws/station/1/query`.
- `stations/waveforms/stations_waveforms.xml`: POST of `scripts/requests/post_waveforms.txt` (level=response; the 162 network-station pairs of the waveform requests, bands HH, BH, EH, SH, 1985 to 2026-12-17).
- `stations/collapses/stations_collapses.xml`: POST of `scripts/requests/post_collapses.txt` (level=response; the 2,191 network-station lines of the regional requests for the 1995 and 2000 collapses, to 8°, bands HH, BH, EH, SH), read by `scripts/16_source_collapses.py`.
- `scripts/00_fetch_stations_and_permits.sh` fetches `stations_look.txt`, the three StationXML files and `wsgs/q5.geojson`; the other station queries above were exploratory and nothing reads them.
- `waveform_requests/<id>.txt` (built by `scripts/04_waveform_requests.py`) POSTed one at a time to `https://service.earthscope.org/fdsnws/dataselect/1/query` by `scripts/04b_download_waveforms.sh` and `04c_download_reverse.sh` (two serial workers, 0.5 s apart) into `waveforms/<id>.mseed`; `waveforms_download.log` lists HTTP code, bytes and seconds of each. Each request asks for the HH, BH, EH and SH channels of the stations within 1.65 degrees operating at the event time (networks NP, YH and RE left out except RE.UPST), from 60 s before to 150 s after the origin; the 1995 and 2000 events also every BH channel up to 300 s.

## Mines

- `msha/Mines.zip` (`Mines.txt` extracted): `https://arlweb.msha.gov/OpenGovernmentData/DataSets/Mines.zip`, the MSHA Mines data set (US Government open data). Used: mine ids 4800152 (Westvaco), 4800154 (Big Island), 4800155 (Tata), 4801295 (American Soda / Solvay), 4800639 (FMC Granger, abandoned).
- `osm/overpass.json`: OpenStreetMap features (industrial areas, mines, rail) in the district, POST `data=<query>` (`--data-urlencode`) to `https://overpass-api.de/api/interpreter`. OpenStreetMap data, (c) OpenStreetMap contributors, ODbL 1.0.
- `wsgs/`: Wyoming State Geological Survey ArcGIS services (`https://portal.wsgs.wyo.gov/ags/rest/services/Minerals?f=json`, `.../Minerals/Mines/MapServer?f=json`, `.../Minerals/Mines/MapServer/<layer>?f=json`, `.../Minerals/Legacy_Maps/MapServer/layers?f=json`, `.../Legacy_Maps/MapServer/790/metadata`). `q5.geojson` and `q6.geojson`, `q51.geojson`: `.../Minerals/Mines/MapServer/<layer>/query` with `geometry=-110.15,41.35,-109.45,41.85`, `geometryType=esriGeometryEnvelope`, `inSR=4326`, `outSR=4326`, `outFields=*`, `f=geojson` (layer 5: permits and R&D licences, the Wyoming DEQ permit areas; layer 51: 2022 top producing mines). Public data of the State of Wyoming.

## Literature

- `crossref/*.json`: `https://api.crossref.org/works?query.bibliographic=<words>&rows=5` for five searches (the file name is the start of the words).
- `lit/board2007.pdf`: Board, Damjanac and Pierce (2007), from the publisher's open page `https://papers.acg.uwa.edu.au/p/711_20_Board/` (PDF `https://papers.acg.uwa.edu.au/d/711_20_Board/20_Board.pdf`); `board2007.txt` by `pdftotext -layout`. Read only.
- Read on the web, not stored: `https://quake.utah.edu/resources/location-computation-1981-2012/` (UUSS velocity model), `https://earthquake.usgs.gov/data/mineblast/map-swy.php`, `https://stacks.cdc.gov/view/cdc/227788` (Swanson and Zipf, 1999).

## Models

- SeisBench PhaseNet weights `original` (Zhu and Beroza, 2019; SeisBench, Woollam et al., 2022), downloaded by SeisBench to its cache on first use.
