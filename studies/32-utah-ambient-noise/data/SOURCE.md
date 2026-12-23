# Data sources

Fetched on 23 December 2026 by `scripts/01_fetch.py`: one request at a time, with pauses and a generic user agent. Downloads are kept as received in `data/`, which is never committed and never executed; Python reads it with `-I`.

| File | From | Notes |
|---|---|---|
| `published/R<period>_USANT15.txt.gz` | https://www.ldeo.columbia.edu/~ekstrom/Projects/ANT/USANT15/ | 11 files, one a period from 5 to 40 s: the Rayleigh-wave phase velocity of each pair of stations. Every pair stands twice, as A-B and as B-A |
| `published/R<period>_USANT15_SUM.txt.gz`, `_WIN` | the same | 22 files: the same from the summers and from the winters alone |
| `stations.xml` | https://service.earthscope.org/fdsnws/station/1/ | places and responses of the LHZ channels of 20 stations |
| `records/<month>/<station>.mseed` | https://service.earthscope.org/fdsnws/dataselect/1/ | LHZ, 1 sample a second, November 2007 to October 2008: 240 files of one station and month, 0.8 GB |

The stations are 19 of the EarthScope Transportable Array (TA) and US.DUG of the United States National Seismic Network. They are listed in `scripts/utah.py`.

## Terms and acknowledgements

- **Published velocities.** Ekström, G. (2017), Short-period surface-wave phase velocities across the conterminous United States, Physics of the Earth and Planetary Interiors 270, 168-175, doi:10.1016/j.pepi.2017.07.010. The author's page asks for this citation and names no licence. So nothing of them is in this repository: the script fetches them, and `results/` and `fig/` hold only numbers over many pairs. seis's own velocities of single pairs are not here either, as a published one could be worked out from them and a median difference; `scripts/03_measure.py` writes them to `data/measured/`.
- **Records.** EarthScope Transportable Array, doi:10.7914/SN/TA; United States National Seismic Network, doi:10.7914/SN/US. Open data, from the NSF SAGE archive that EarthScope runs; cite the networks.
- **Reference model.** Song, Helmberger & Zhao (1996), doi:10.1111/j.1365-246X.1996.tb06531.x, as Table 1 of Ford, Dreger & Walter (2008), doi:10.1785/gssrl.79.5.637, prints it.
