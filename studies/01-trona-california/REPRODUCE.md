# Reproduce: Two years of seismicity near Trona, California

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/01-trona-california/. The raw data (about 830 MB) is not included: `data/SOURCE.md` lists every query and the terms of each source.

The study ran on seis 0.1.0 at commit bbe14a08591c0b98bf95f18a02dc7ee951f35109. Later versions of seis renamed some of the functions these scripts call, so use that commit.

1. Make a Python 3.14 environment with the versions in `environment.json` (installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
       obsplus==0.3.5 obspy==1.5.2 matplotlib==3.11.2
   ```

2. Run everything from this folder. It first fetches the catalogs, station metadata, faults and ruptures into `data/` (`scripts/00_fetch_data.sh`, the queries in `data/SOURCE.md`) and then the waveforms (`scripts/02b_download_waveforms.sh`); both skip files they already have. The services return what they hold today, so a few later-reviewed events can differ:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`. Its last steps draw the figures (`scripts/24_figures.py`), run the bug reproductions in `scripts/repro/` and the comparison with the first run (`scripts/25_acceptance.py`), and delete the large working tables in `results/` (`scripts/26_cleanup.py`; `KEEP_TABLES=1` keeps them). With the data already in `data/`, `OFFLINE=1 bash scripts/run_all.sh` skips the downloads. The GrowClust bootstrap takes the longest, about half an hour.

   `results/changes.csv` compares field by field with the first run. To recompute it, copy that run's `results/` folder (this study's `results/` at seis_studies commit `cc0e0e5`) to `previous/results/` first; without it the step leaves the comparison out. `results/acceptance.json` needs only the first run's headline numbers, which the script holds.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
