# Data sources

Fetched on 24 December 2026 by `scripts/01_fetch.py`: one request at a time, with pauses and a generic user agent. Downloads are kept as received in `data/`, which is never committed and never executed; Python reads it with `-I`.

| File | From | Notes |
|---|---|---|
| `published/qtm_final_12dev.hypo`, `qtm_final_9.5dev.hypo` | https://service.scedc.caltech.edu/ftp/QTMcatalog/ | the lines from 8 to 11 June 2016 of the published catalog, by asking for a part of each file (101 and 214 MB): the strict list (12 median absolute deviations) and the loose one (9.5) |
| `network/<time>.xml` | https://service.scedc.caltech.edu/fdsnws/event/1/ | the events of the Southern California Seismic Network within 0.14° of the mainshock on 10 and 11 June, with their picks: 16 files, 0.13 GB |
| `records/<day>/<station>.mseed` | https://service.scedc.caltech.edu/fdsnws/dataselect/1/ | three components at 100 or 200 samples a second. 9 to 11 June at the 12 nearest sites, 8 June at the 8 used for detection; 1.4 GB |
| `records/<day>/YN.<station>.<band>.mseed` | https://service.earthscope.org/fdsnws/dataselect/1/ | the same from four stations of the temporary network YN, from 5 h on 10 June to the end of 11 June, at 200 samples a second; 0.5 GB |
| `network/stations_*.xml` | the station services of both | places of the stations |

The stations are listed, with the rules by which they were chosen, in `scripts/case.py`. PB.B082 has no records from 05:32 to 22:44 on 11 June in either archive.

## Terms and acknowledgements

- **The published catalog (QTM).** Ross, Z. E., Trugman, D. T., Hauksson, E. & Shearer, P. M. (2019), Searching for hidden earthquakes in Southern California, Science 364, 767-771, doi:10.1126/science.aaw6888. Its page (https://scedc.caltech.edu/data/qtm-catalog.html) asks for this citation and names no licence. So nothing of its events is in this repository: the script fetches them, and `results/` and `fig/` hold only counts and shares over ten events or more. The times of this study's own new events are not here either, as many of the published ones could be read from them; the scripts write them to `data/measured/`.
- **Events, picks and records of the Southern California Seismic Network**: California Institute of Technology and U.S. Geological Survey Pasadena (1926), doi:10.7914/SN/CI; Southern California Earthquake Data Center (2013), Caltech, doi:10.7909/C3WD3XH1. The terms (https://registry.opendata.aws/southern-california-earthquakes/) grant "the non-exclusive, royalty free, non-transferable, worldwide right and license to use, reproduce and publicly display in all media public data from the Southern California Seismic Network", and the data center asks for these citations (https://scedc.caltech.edu/about/citation.html).
- **Records of the ANZA network** (AZ): Vernon, F. (1982), doi:10.7914/SN/AZ. **Records of the borehole stations** (PB): the Plate Boundary Observatory, now part of the Network of the Americas, operated by EarthScope.
- **Records of the San Jacinto Fault Zone Experiment** (YN): Vernon, F. & Ben-Zion, Y. (2010), doi:10.7914/SN/YN_2010. Open data, from the NSF SAGE archive that EarthScope runs; cite the network.
