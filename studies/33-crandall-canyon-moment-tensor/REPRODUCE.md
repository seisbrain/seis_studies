# Reproducing "Crandall Canyon: collapse or quake?"

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/33-crandall-canyon-moment-tensor/. The raw data is not included: the first script downloads it again (37 MB, a few minutes), on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" matplotlib
   ```

2. Build the original ISOLA from the seis sources at the same commit, which vendor it (this needs CMake, Ninja, gfortran and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   The whole run took 21 minutes on 24 cores, much of it for the Green's functions, which use all of them. A small run, with 6 made-up events of each kind in place of 100: `N_EVENTS=6 bash scripts/run_all.sh`. For other events, change `scripts/case.py`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
