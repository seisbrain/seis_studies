# Reproducing Transportable Array: triggers

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/11-transportable-array-triggers/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit 12fec0c42d1641ef5de059da12d05f4818e26159; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@12fec0c42d1641ef5de059da12d05f4818e26159" "obsplus==0.3.5" matplotlib
   ```

   The oracle the study compares seis with is ObsPy itself (1.5.2, installed with seis): `scripts/40_oracle_obspy.py` runs each of ObsPy's processing steps on seis's output from the step before.

2. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
