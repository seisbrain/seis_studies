# Reproduce: Mining-induced seismicity in the Green River trona district, Wyoming

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/02-green-river-wyoming/. The raw data (about 340 MB) is not included: `data/SOURCE.md` lists every query and the terms of each source.

The study ran on seis 0.1.0 at commit bbe14a08591c0b98bf95f18a02dc7ee951f35109. Later versions of seis renamed some of the functions these scripts call, so use that commit.

1. Make a Python 3.14 environment with the versions in `environment.json` (installing seis from git needs a Rust toolchain; SeisBench downloads the PhaseNet weights on first use):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
       seisbench==0.13.0 obsplus==0.3.5 obspy==1.5.2 matplotlib==3.11.2
   ```

2. Run everything from this folder. It first fetches the station metadata and permit areas (`scripts/00_fetch_stations_and_permits.sh`), the catalog and phase data (`01`, `02`) and the waveforms (`04b`), each skipping files it already has; `data/SOURCE.md` gives every query and the terms of each source:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`. Its last steps draw the figures (`scripts/19_figures.py`) and run the bug reproductions in `scripts/repro/` and the acceptance checks (`scripts/20_acceptance.py`). With the data already in `data/`, `OFFLINE=1 bash scripts/run_all.sh` skips the downloads.

   `results/changes.csv` compares with the previous run. To recompute it, copy that run's `results/` folder (this study's `results/` at seis_studies commit `cc0e0e5`) to `previous/results/` first; without it the step leaves the comparison out.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
