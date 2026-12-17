# Reproduce: Two years of seismicity near Trona, California

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/01-trona-california/. The raw data (about 830 MB) is not included: `data/SOURCE.md` lists every query and the terms of each source.

The study ran on seis 0.1.0 at commit db759e8a87c8ca63e596c5dc0a56d94a13b28b99. Later versions of seis renamed some of the functions these scripts call, so use that commit.

1. Make a Python 3.14 environment with the versions in `environment.json` (installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@db759e8a87c8ca63e596c5dc0a56d94a13b28b99" \
       obsplus==0.3.5 obspy==1.5.2 matplotlib==3.11.2 cartopy==0.26.0
   ```

2. Fetch the catalogs, station metadata, faults and ruptures into `data/` with the queries in `data/SOURCE.md`, keeping the file names given there. The waveforms are fetched by step 3 (`scripts/02b_download_waveforms.sh`).

3. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`. The bug reproductions run one by one: `python -I scripts/repro/<name>.py`.
