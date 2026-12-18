# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/obsplus/`: obsplus datasets

Downloaded by obsplus 0.3.5 itself (`obsplus.load_dataset(name)` with `OPSDATA_PATH=data/obsplus`), which `scripts/fetch_obsplus.py` runs for the datasets this study uses: `crandall_test`.

- `crandall_test`: the 2007 Crandall Canyon mine collapse, Utah: 8 UUSS events, 2007-08-06 to 08-07, UUSS ML 1.17–3.92, with 614 analyst picks, 17 stations (StationXML with responses) and event waveforms.
- `bingham_test`: the 2013 Bingham Canyon (Manefay) mine landslide, Utah: 11 UUSS events, 2013-04-04 to 04-11, with 233 analyst picks, 14 stations and event waveforms.
- `ta_test`: ten days (2007-02-15 to 02-25) of continuous USArray Transportable Array data at M11A and M14A (six VH channels) with responses, and no catalog.

Each dataset's own `readme.txt` describes it. References: Pechmann, J. C., et al. (2008), SRL 79(5), 620–636, doi:10.1785/gssrl.79.5.620; Pankow, K. L., et al. (2014), Geology 42(2), 115–118, doi:10.1130/G34869.1.

Terms: obsplus is distributed under the GNU Lesser General Public License v3.0; the data are from the University of Utah Seismograph Stations (UU, doi:10.7914/SN/UU) and the USArray Transportable Array (TA, doi:10.7914/SN/TA), open with acknowledgement.
