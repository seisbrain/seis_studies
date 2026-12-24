# Data sources

`scripts/01_fetch.py` downloads the records and responses into `data/records/<event>/`, one request at a time, with pauses and a generic user agent. They are never committed and never executed, and Python reads them with `-I`. Fetched on 24 December 2026: 64 files, 36 MB.

| File | From | Notes |
|---|---|---|
| `records/<event>/<station>.mseed` | https://service.earthscope.org/fdsnws/dataselect/1/ | BHZ, BHN and BHE, 40 samples a second, from 3 hours before the event to 10 minutes after it |
| `records/<event>/<station>.xml` | https://service.earthscope.org/fdsnws/station/1/ | places, directions and responses of these channels |

The stations, 16 for each event, are those of the paper's Figures 3 and 4. `scripts/case.py` lists them, with the times and epicentres of the two events, which are those of the University of Utah Seismograph Stations as the [ComCat catalog](https://earthquake.usgs.gov/earthquakes/search/) holds them (public domain).

`data/derived/` holds what the scripts compute and read again: the Green's functions, and the first seconds of the P waves.

## Terms and acknowledgements

EarthScope Transportable Array (TA), doi:10.7914/SN/TA; United States National Seismic Network (US), doi:10.7914/SN/US; University of Utah Regional Seismic Network (UU), doi:10.7914/SN/UU. Open data, from the NSF SAGE archive that EarthScope runs; cite the networks.

## `scripts/others.py`: numbers of the paper

Ford, S. R., Dreger, D. S., & Walter, W. R. (2008). Source Characterization of the 6 August 2007 Crandall Canyon Mine Seismic Event in Central Utah. *Seismological Research Letters*, 79(5), 637–644. <https://doi.org/10.1785/gssrl.79.5.637>, read as the [accepted manuscript](https://www.osti.gov/biblio/1332981). Single numbers, with this citation:

- **`TENSORS`**: the collapse's from equation 6. The paper prints no tensor of the earthquake: it is put together here from the sizes and directions of the three axes in Figure 2. These are rounded to whole degrees, so the tensor is right to about 1°.
- **`CRACK`**: the horizontal crack that closes, of the same equation.
- **`PAPER`**: depth, moment, magnitude and fit, from the text and Figure 2.
- **`FIT_BY_DEPTH`**: read from the inset of Figure 8, for which the paper prints no numbers. A script found the middle of each dot in the page, drawn at 600 dots an inch. One point of % is 33 pixels, and the dots are 40 wide. The one value that the text prints too, 54.1 at 1 km, comes out as 54.0, so the others should be right to about 0.2. The dots at 0.6 and 0.8 km overlap; their middles were set by eye, to about 0.3.
- **`PEAKS`**: the largest displacement at each station, printed in Figures 3 and 4.
- **`MODEL`** in `scripts/case.py`: Table 1, after Song, X. J., Helmberger, D. V., & Zhao, L. (1996), doi:10.1111/j.1365-246X.1996.tb06531.x.
