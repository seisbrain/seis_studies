# Reproducing "Synthetic: a mine"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/30-mine/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit 13dd55506317ed1d765bd3170db6a5c4a36c0ace; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@13dd55506317ed1d765bd3170db6a5c4a36c0ace" matplotlib pyproj
   ```

2. Build the original programs, SPECFEM2D, which makes the waves, and Hypoinverse and NonLinLoc, with which seis's are compared, from the seis sources at the same commit (this needs CMake, Ninja, gfortran and a C compiler, and downloads SPECFEM2D):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin 13dd55506317ed1d765bd3170db6a5c4a36c0ace
   git -C seis-src checkout 13dd55506317ed1d765bd3170db6a5c4a36c0ace
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   The simulations take some 11 hours of one core in all (`WORKERS` sets how many run at a time); those that are done are kept in `data/waves/`. For your own mine, change `scripts/case.py` first.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
