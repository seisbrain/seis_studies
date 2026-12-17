# Reproduce: Mining-induced seismicity in the Green River trona district, Wyoming

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/02-green-river-wyoming/. The raw data (about 340 MB) is not included: `data/SOURCE.md` lists every query and the terms of each source.

The study ran on seis 0.1.0 at commit 1363348bbbee9f959844b707f34db78aa644b4a0. Later versions of seis renamed some of the functions these scripts call, so use that commit.

1. Make a Python 3.14 environment with the versions in `environment.json` (installing seis from git needs a Rust toolchain; SeisBench downloads the PhaseNet weights on first use):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@1363348bbbee9f959844b707f34db78aa644b4a0" \
       seisbench==0.13.0 obsplus==0.3.5 obspy==1.5.2 matplotlib==3.11.2 cartopy==0.26.0
   ```

2. Fetch the station metadata, mine and permit data with the commands in `data/SOURCE.md` (sections "Stations and waveforms" and "Mines"), keeping the file names given there. The catalog, phase data and waveforms are fetched by step 3.

3. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`, and runs the bug reproductions in `scripts/repro/` last.
