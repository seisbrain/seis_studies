# Data sources

Fetched on DATE (UTC) by the numbered fetch scripts in `../scripts/`, with a generic user agent. Downloads are kept as received in `data/`, which is never committed and never executed; Python reads it with `-I`.

| File | Query | Fetched by | Notes |
|---|---|---|---|
| `catalog.csv` | `https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&...` | `scripts/01_fetch_catalog.sh` | N events |

## Terms and acknowledgements

- **USGS ComCat.** U.S. Government public-domain works; credit the ANSS Comprehensive Catalog.
- **Network data.** Cite each network's DOI (for example the SCSN, doi:10.7914/SN/CI) and its data centre's terms.
