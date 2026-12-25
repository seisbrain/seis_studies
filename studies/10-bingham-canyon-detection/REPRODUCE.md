# Reproducing Bingham Canyon: event detection

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/10-bingham-canyon-detection/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" "obsplus==0.3.5" "obspy==1.5.2" matplotlib
   ```

2. Install and build the original programs the study compares seis with, its oracles. ObsPy 1.5.2 was installed in step 1. filterpicker 1.1.0 (M. Bagagli's Python reimplementation of FilterPicker) and PyOcto 0.2.2 come from PyPI (PyOcto's C++ core compiles on install), without the dependencies seis already has; PyOcto also needs pyproj, which seis does not install; 3.8.0 is the version used here. Hypoinverse 1.41, `hyp2000`, is built from the seis sources at the same commit, which vendor it (this needs CMake, Ninja, make, gfortran, a C compiler, curl, sha256sum and the internet; HypoDD is not needed here). `scripts/run_all.sh` also builds it in double precision with more precise angle constants, an experiment and no oracle, from `SEIS_SOURCE` (this needs Perl):

   ```bash
   pip install --no-deps filterpicker==1.1.0 pyocto==0.2.2
   pip install pyproj==3.8.0
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin" SEIS_SOURCE="$PWD/seis-src"
   ```

3. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`; the oracle step stops with a message if `SEIS_BIN_DIR` or `SEIS_SOURCE` is not set.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
