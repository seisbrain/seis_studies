# Data sources for the Trona case study

The run shown uses the catalogs, station metadata, faults and ruptures fetched on 2026-12-17, and the waveforms fetched on 2026-12-19 (byte for byte those of 2026-12-17), with the study's scripts: `scripts/00_fetch_data.sh` with the user agent `generic-research-client/1.0`, and `scripts/02b_download_waveforms.sh` with `Mozilla/5.0 (generic research client)`, sequentially or at most three connections at a time. The counts below are those of a first download on 2026-12-16 unless a second is given. Downloaded files are data only: nothing here is executed, and Python reads them with `python -I` from scripts kept in `../scripts/`.

`scripts/00_fetch_data.sh` repeats every query below that the scripts depend on, and writes `scedc_events/months.txt` and `fm_ids.txt` (the ids of the focal-mechanism query) itself; the first looks (`test_scedc.xml`, `stations_text.txt`, the 2019 detail files) are not repeated.

Study period: 2024-12-16T00:00 to 2026-12-16T00:00 UTC. Study box: 35.49–36.03° N, 117.72–117.04° W (about 60 × 60 km centred on Trona, 35.76° N 117.37° W).

## Event catalogs

| File | Query | Notes |
|---|---|---|
| `comcat_wide.csv` | `https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2024-12-16&endtime=2026-12-16&minlatitude=35.3&maxlatitude=36.2&minlongitude=-117.9&maxlongitude=-116.9&orderby=time-asc&limit=20000` | 5972 events; the look-around used to choose the box |
| `comcat.csv` | same, with `minlatitude=35.49&maxlatitude=36.03&minlongitude=-117.72&maxlongitude=-117.04` | 2656 events (2653 earthquakes, 3 quarry blasts) |
| `scedc_events/ev_<month>.xml` | `https://service.scedc.caltech.edu/fdsnws/event/1/query?starttime=<month start>&endtime=<next month start>&minlatitude=35.49&maxlatitude=36.03&minlongitude=-117.72&maxlongitude=-117.04&includearrivals=true` (25 requests, one per month, `months.txt`) | SCSN QuakeML with picks, arrivals and polarities: 2663 events (2658 earthquakes); 109,414 picks read in the first run, 109,377 pick elements in the second download (`results/input.json`). The SCEDC event service ignores `latitude/longitude/maxradius` (it returned all of southern California), so the box parameters are used. |
| `test_scedc.xml` | `https://service.scedc.caltech.edu/fdsnws/event/1/query?eventid=41492064&includearrivals=true` | the first look at one event (the Mw 3.6 of 2026-06-22) |
| `comcat_focal-mechanism.geojson`, `comcat_moment-tensor.geojson` | ComCat query as `comcat.csv` with `format=geojson&producttype=focal-mechanism` (204 events) or `producttype=moment-tensor` (1 event) | |
| `comcat_detail/<id>.geojson` | `https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=<id>&format=geojson` for the 204 ids in `fm_ids.txt` | nodal planes of the SCSN (HASH) `focal-mechanism` products and the moment tensors (CI TMTS, USGS Mwr) of ci41492064 |
| `comcat_detail_ci38457511.geojson`, `comcat_detail_ci38443183.geojson` | ComCat detail of the 2019 M7.1 and M6.4 | used to find their ShakeMap rupture files |

## Stations

| File | Query | Notes |
|---|---|---|
| `stations_text.txt` | `https://service.scedc.caltech.edu/fdsnws/station/1/query?latitude=35.76&longitude=-117.37&maxradius=0.75&starttime=2024-12-16T00:00:00&endtime=2026-12-16T00:00:00&level=channel&format=text&channel=HH?,EH?,BH?,HN?,HS?` | the first look (the service refuses dates without a time) |
| `stations_1deg.xml` | `https://service.scedc.caltech.edu/fdsnws/station/1/query?latitude=35.76&longitude=-117.37&maxradius=1.0&starttime=2024-12-16T00:00:00&endtime=2026-12-16T00:00:00&level=response&channel=HH?,EH?,BH?,HN?,HS?` | StationXML with responses: 75 stations, 718 channel epochs (CI, NN, NP, PB, CE, GS) |

## Waveforms

| Files | Query | Notes |
|---|---|---|
| `waveforms/events/req_<batch>_<n>.mseed` | `POST https://service.scedc.caltech.edu/fdsnws/dataselect/1/query` with the bodies in `waveform_requests/events/` (made by `scripts/02_waveform_requests.py`, sent by `scripts/02b_download_waveforms.sh`) | One request per event: the 1004 earthquakes of M ≥ 1.0 (`waveform_requests/events.csv`), channels HHZ, HHN, HHE of the 24 broadband stations within 0.65° of Trona that SCEDC archives (CI.CCC CLC DAW DTP FSR GSC JRC2 LRL MPM RPK RRC SEV SLA SRT TOW2 WBM WBP WCS2 WMF WNM WRC2 WRV2 WVP2, NN.QSM), origin − 10 s to origin + 35 s. SCEDC's POST service returns no data (HTTP 204) for wildcard channels (`HH?`), so the channels are listed. The PB borehole EH channels and CI.APL were not available from SCEDC. The script prints the HTTP status of every request. |

## Faults and 2019 ruptures

| File | Query | Notes |
|---|---|---|
| `cgs_qfaults.geojson` | `https://gis.conservation.ca.gov/server/rest/services/CGS/FAM_QFaults/MapServer/0/query?where=1%3D1&geometry=-118.0,35.3,-116.8,36.2&geometryType=esriGeometryEnvelope&inSR=4326&spatialRel=esriSpatialRelIntersects&outFields=FLT_NAME,FLT_AGE,LTYPE,SECT_NAME&outSR=4326&f=geojson` | California Geological Survey, Fault Activity Map of California (Quaternary faults), 2103 line features |
| `rupture_2019_M7.1_us.json`, `rupture_2019_M6.4_us.json` | `https://earthquake.usgs.gov/product/shakemap/ci38457511/us/1565900214365/download/rupture.json`, `https://earthquake.usgs.gov/product/shakemap/ci38443183/us/1574877384379/download/rupture.json` | USGS ShakeMap finite-fault outlines (reference: ARIA coseismic interferogram from ALOS-2); their surface edges are drawn as the 2019 ruptures |

The USGS Quaternary fault ArcGIS service (`earthquake.usgs.gov/arcgis/rest/services/haz/Qfaults`) did not answer within two minutes and was not used.

## Terms and acknowledgements

- **SCSN / SCEDC.** Waveforms, picks, station metadata and the catalog come from the Southern California Seismic Network (network CI, doi:10.7914/SN/CI), operated by Caltech and the USGS, distributed by the Southern California Earthquake Data Center (SCEDC, 2013, doi:10.7909/C3WD3XH1). SCEDC asks users to acknowledge it and cite these DOIs; the data are openly available. NN (Nevada Seismic Network, doi:10.7914/SN/NN; station QSM gave waveforms), NP, PB, CE and GS station metadata were served by SCEDC; cite their operators when reusing them.
- **USGS ComCat and ShakeMap.** USGS products are U.S. Government public-domain works; the ANSS Comprehensive Catalog is credited to the ANSS/USGS.
- **CGS Fault Activity Map.** California Geological Survey data, distributed openly by the California Department of Conservation; credit CGS (Jennings & Bryant, 2010, Fault Activity Map of California, Geologic Data Map No. 6).
