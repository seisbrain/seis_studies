# Data sources (Green River trona district case study)

The catalog, stations, waveforms and permit areas that the scripts fetch were fetched on 2026-12-25 (UTC), and the rest on 2026-12-17, by the scripts in `../scripts/` or by the commands below, with a generic user agent (`Mozilla/5.0 (generic research client)` for the first ComCat and Crossref calls, `generic-research-client/1.0` for all others). The catalog's queries end at 2026-12-17. Against the catalog of 2026-12-17 one field differs, the time of the last update of uu80157966 (now 2026-12-21, a US product that the study does not use). No personal details were sent. Downloads are kept as received; each source has its own directory, and nothing in `data/` is executed. Python that reads these files ran with `-I`.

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
- `stations/collapses/stations_collapses.xml`: POST of `scripts/requests/post_collapses.txt` (level=response; 2,191 network-station lines, bands HH, BH, EH, SH, covering the stations of the 1995 and 2000 collapse waveforms), read by `scripts/16_source_collapses.py`. The collapse waveform requests of `scripts/04_waveform_requests.py` ask for every BH channel worldwide (`* * * BH?`) from 60 s before to 300 s after each collapse; `16_source_collapses.py` keeps the stations within 450 km.
- `scripts/00_fetch_stations_and_permits.sh` fetches `stations_look.txt`, the three StationXML files and `wsgs/q5.geojson`; the other station queries above were exploratory and nothing reads them.
- `waveform_requests/<id>.txt` (built by `scripts/04_waveform_requests.py`) POSTed one at a time to `https://service.earthscope.org/fdsnws/dataselect/1/query` by `scripts/04b_download_waveforms.sh` and `04c_download_reverse.sh` (two serial workers, 0.5 s apart) into `waveforms/<id>.mseed`; `waveforms_download.log` lists the HTTP code of each. A download is kept only on HTTP 200; HTTP 204 (no data) leaves `<id>.mseed.nodata`, and any other answer stops the download. Each request asks for the HH, BH, EH and SH channels of the stations within 1.65 degrees operating at the event time (networks NP, YH and RE left out except RE.UPST), from 60 s before to 150 s after the origin; the 1995 and 2000 events also every BH channel up to 300 s.
- The 1995 records of network XH (CYF, GAR, LMP, MDW, MLC, PHR, RCC, RTS, SRS, WCP and WMT; BHE, BHN and BHZ) are left out by the scripts: the archive delivers their decimals (float32) as Steim1 integers, with values near ±1.1 × 10⁹ that are not counts. The records of KN.AML, KN.UCH and XA.MM04 (1995) and of KN.ERPT, KN.KZA and XS.S01 (2000) hold values beyond 10⁸ that are not counts either (most of them −2³¹ or 2²⁸); no magnitude, spectrum or EH count uses them. XS.S01 stays in the counts of all 2000 records in `results/oracle_sourcespec.json` (`clipping`).

## Mines

- `msha/Mines.zip` (`Mines.txt` extracted): `https://arlweb.msha.gov/OpenGovernmentData/DataSets/Mines.zip`, the MSHA Mines data set (US Government open data). Used: mine ids 4800152 (Westvaco), 4800154 (Big Island), 4800155 (Tata), 4801295 (American Soda / Solvay), 4800639 (FMC Granger, abandoned).
- `osm/overpass.json`: OpenStreetMap features (industrial areas, mines, rail) in the district, POST `data=<query>` (`--data-urlencode`) to `https://overpass-api.de/api/interpreter`. OpenStreetMap data, (c) OpenStreetMap contributors, ODbL 1.0.
- `wsgs/`: Wyoming State Geological Survey ArcGIS services (`https://portal.wsgs.wyo.gov/ags/rest/services/Minerals?f=json`, `.../Minerals/Mines/MapServer?f=json`, `.../Minerals/Mines/MapServer/<layer>?f=json`, `.../Minerals/Legacy_Maps/MapServer/layers?f=json`, `.../Legacy_Maps/MapServer/790/metadata`). `q5.geojson` and `q6.geojson`, `q51.geojson`: `.../Minerals/Mines/MapServer/<layer>/query` with `geometry=-110.15,41.35,-109.45,41.85`, `geometryType=esriGeometryEnvelope`, `inSR=4326`, `outSR=4326`, `outFields=*`, `f=geojson` (layer 5: permits and R&D licences, the Wyoming DEQ permit areas; layer 51: 2022 top producing mines). Public data of the State of Wyoming.

## Literature

- `crossref/*.json`: `https://api.crossref.org/works?query.bibliographic=<words>&rows=5` for five searches (the file name is the start of the words).
- `lit/board2007.pdf`: Board, Damjanac and Pierce (2007), from the publisher's open page `https://papers.acg.uwa.edu.au/p/711_20_Board/` (PDF `https://papers.acg.uwa.edu.au/d/711_20_Board/20_Board.pdf`); `board2007.txt` by `pdftotext -layout`. Read only.
- Read on the web, not stored: `https://quake.utah.edu/resources/location-computation-1981-2012/` (UUSS velocity model), `https://earthquake.usgs.gov/data/mineblast/map-swy.php`, `https://stacks.cdc.gov/view/cdc/227788` (Swanson and Zipf, 1999).

## Models

- SeisBench PhaseNet weights `original`, version 2 (Zhu and Beroza, 2019; SeisBench, Woollam et al., 2022), downloaded by SeisBench to its cache on first use.

## Networks in the downloaded waveforms

Every network with a trace in `waveforms/`, with the description and DOI from its StationXML. Cite each network whose data you reuse. Temporary networks that reuse a code list every matching DOI.

| Code | Network and citation |
|---|---|
| AZ | ANZA Regional Network (ANZA) (from 1982), https://doi.org/10.7914/SN/AZ |
| BK | Berkeley Digital Seismograph Network (BDSN) (from 1980), https://doi.org/10.7932/BDSN |
| BL | Brazilian Lithospheric Seismic Project (BLSP), no DOI |
| C0 | Colorado Geological Survey Seismic Network (CGSSN) (from 2016), https://doi.org/10.7914/SN/C0 |
| CD | China Digital Seismograph Network (CDSN) (from 1986), https://doi.org/10.7914/SN/CD |
| CI | Southern California Seismic Network (SCSN) (from 1926), https://doi.org/10.7914/SN/CI |
| CN | Canadian National Seismograph Network (CNSN) (from 1902), https://doi.org/10.7914/SN/CN |
| CZ | Czech Regional Seismic Network (CRSN) (from 1973), https://doi.org/10.7914/SN/CZ |
| G | GEOSCOPE - French Global Network of Seismological Broadband Stations (GEOSCOPE) (from 1982), https://doi.org/10.18715/GEOSCOPE.G |
| GE | GEOFON (from 1991), https://doi.org/10.14470/TR560404 |
| GR | German Regional Seismic Network (GR) (from 1976), https://doi.org/10.25928/mbx6-hr74 |
| GS | US Geological Survey Networks (from 1980), https://doi.org/10.7914/SN/GS |
| GT | Global Telemetered Seismograph Network (USAF/USGS) (GTSN) (from 1993), https://doi.org/10.7914/SN/GT |
| H2 | Hawaii 2 Observatory (H2O), no DOI |
| IC | New China Digital Seismograph Network (NCDSN) (from 1992), https://doi.org/10.7914/SN/IC |
| II | Global Seismograph Network - II (GSN/II) (from 1986), https://doi.org/10.7914/SN/II |
| IM | International Miscellaneous Stations (IMS) (from 1965), https://doi.org/10.7914/vefq-vh75 |
| IU | Global Seismograph Network (GSN - IRIS/USGS) (GSN) (from 1988), https://doi.org/10.7914/SN/IU |
| KN | Kyrgyz Seismic Telemetry Network (KNET) (from 1991), https://doi.org/10.7914/SN/KN |
| KZ | Kazakhstan Network (KZNET) (from 1994), https://doi.org/10.7914/SN/KZ |
| LB | Leo Brady Network (LB), no DOI |
| LD | Lamont-Doherty Cooperative Seismographic Network (LCSN) (from 1970), https://doi.org/10.7914/SN/LD |
| MN | Mediterranean Very Broadband Seismographic Network (MedNet) (from 1988), https://doi.org/10.13127/sd/fbbbtdtd6q |
| NM | Cooperative New Madrid Seismic Network (from 1977), https://doi.org/10.7914/8q4p-eq15 |
| PS | Pacific21 (ERI/STA), no DOI |
| RE | US Bureau of Reclamation Seismic Networks, no DOI |
| TA | USArray Transportable Array (EarthScope_TA) (from 2003), https://doi.org/10.7914/SN/TA |
| TW | Broadband Array in Taiwan for Seismology (BATS) (from 1994), https://doi.org/10.7914/SN/TW |
| UO | Pacific Northwest Seismic Network - University of Oregon (PNSN-UO) (from 1990), https://doi.org/10.7914/SN/UO |
| US | United States National Seismic Network (USNSN) (from 1990), https://doi.org/10.7914/SN/US |
| UU | University of Utah Regional Seismic Network (Utah Network) (from 1962), https://doi.org/10.7914/SN/UU |
| UW | Pacific Northwest Seismic Network (PNSN) (from 1963), https://doi.org/10.7914/SN/UW |
| XA | Missouri to Massachusetts Array (MOMA) (from 1995), https://doi.org/10.7914/SN/XA_1995 |
| XB | Southwest Pacific Seismic Experiment (Fiji or SPASE) (from 1993), https://doi.org/10.7914/SN/XB_1993 |
| XC | Geodynamics of the Yellowstone Hotspot from Seismic and GPS imaging (Yellowstone Hot Spot) (from 2000), https://doi.org/10.7914/SN/XC_2000 |
| XD | Seismic investigations of the Lithospheric Structure of the Tanzanian Craton (Tanzania) (from 1994), https://doi.org/10.7914/SN/XD_1994; Natural Seismicity Investigation of Active Continental Breakup in the Woodlark Basin (Woodlark) (from 1999), https://doi.org/10.7914/SN/XD_1999 |
| XE | BBand Andean Joint Exp. / Seismic Exploration of Deep Andes (Banjo/SEDA) (from 1994), https://doi.org/10.7914/SN/XE_1994; Broadband Experiment Across the Alaska Range (BEAAR) (from 1999), https://doi.org/10.7914/SN/XE_1999 |
| XG | Eastern Turkey Seismic Experiment: Lithospheric Structure in an Active Continental Collision Zone (Eastern Turkey) (from 1999), https://doi.org/10.7914/SN/XG_1999 |
| XH | Colorado Plateau-Great Basin Network, Basin & Range Add On (CPGB) (from 1994), https://doi.org/10.7914/SN/XH_1994 |
| XK | Lithospheric Structure and Evolution of the Rocky Mountain Transect (CDROM) (from 1999), https://doi.org/10.7914/SN/XK_1999 |
| XL | An asthenosphere-lithosphere probe in North America (DeepProbe) (from 1997), https://doi.org/10.7914/SN/XL_1997 |
| XM | Colorado Plateau/Rio Grand Rift/Great Plains Seismic Transect (RISTRA) (from 1999), https://doi.org/10.7914/SN/XM_1999 |
| XS | Montana BB Array (Montana) (from 1999), https://doi.org/10.7914/SN/XS_1999 |
| XT | Seismic Probing of the Ontong-Java Plateau (Java) (from 1994), https://doi.org/10.7914/SN/XT_1994; Colorado BB Array - Lodore (LODORE) (from 1997), https://doi.org/10.7914/SN/XT_1997 |
| XW | Multidisciplinary Investigation of the Mountain Building in the Tien Shan (GHENGIS) (from 1997), https://doi.org/10.7914/SN/XW_1997 |
| XY | Imaging the Seismogenic Zone with Geodesy and Seismology (Nicoya) (from 1999), https://doi.org/10.7914/SN/XY_1999 |
| YA | Crustal Structure of Coso Geothermal Field, California (Coso Geothermal Field) (from 1998), https://doi.org/10.7914/SN/YA_1998 |
| YF | Midsea - Mantle Investigation of the Deep Suture between Eurasia and Africa (MIDSEA) (from 1999), https://doi.org/10.7914/SN/YF_1999 |
| YH | Imaging Galapagos Upwelling & Neotectonics of the Archipelago (IGUANA) (from 1999), https://doi.org/10.7914/8t8q-5r03 |
| YI | Antarctic Network of Unattended Broadband Seismometers (ANUBIS) (from 1997), https://doi.org/10.7914/SN/YI_1997 |
