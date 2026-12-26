# Reproducing Ridgecrest: velocity changes (dv/v)

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/17-ridgecrest-dvv/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" matplotlib
   ```

   The oracle script `scripts/40_oracle_dvv.py` compares seis with ObsPy 1.5.2 (installed above by the extra `obspy`) and with SeisDvv.jl, the original of seis's dv/v methods, run through Julia 1.10 as seis's oracle tests run it. Make the pinned Julia project once with the setup script of a seis checkout at the same commit (it downloads several GB), and point the script at it and at Julia:

   ```bash
   julia src/seis/test/reference/dvv/setup.jl ~/seisdvv-project    # in the seis checkout
   export SEIS_SEISDVV_PROJECT=~/seisdvv-project SEIS_JULIA="$(command -v julia)"
   ```

2. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`. The whole run took 13 to 18 minutes, with the data already on disk.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
