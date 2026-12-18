# Reproduce: Crandall Canyon: source spectra and shaking

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/13-crandall-canyon-source/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit bbe14a08591c0b98bf95f18a02dc7ee951f35109; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@bbe14a08591c0b98bf95f18a02dc7ee951f35109" "obsplus==0.3.5" matplotlib pyyaml
   ```

   SourceSpec 1.8 needs older Matplotlib and SciPy than seis, so it gets its own environment beside the first one; the script that runs it calls its `source_spec` command (set `SOURCESPEC` to use another path):

   ```bash
   python3.12 -m venv .venv-sourcespec
   .venv-sourcespec/bin/pip install sourcespec==1.8 six matplotlib==3.8.4 scipy==1.13.1 numpy==2.2.6 obspy==1.5.2
   ```

2. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
