# Reproducing "Synthetic: a velocity model from arrival times"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/28-velocity-model-from-picks/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit 74fb8ca66d440b7e3ad197bb2c8f5c406e6c5830; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@74fb8ca66d440b7e3ad197bb2c8f5c406e6c5830" matplotlib scipy ttcrpy==1.6.0 pyproj
   ```

2. Build the original programs the study compares seis with, from the seis sources at the same commit. They vendor Hypoinverse and NonLinLoc; VELEST is downloaded from ETH Zurich (this needs CMake, Ninja, gfortran and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout 74fb8ca66d440b7e3ad197bb2c8f5c406e6c5830
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   export SEIS_SOURCE="$PWD/seis-src"
   ```

   From `SEIS_SOURCE`, `scripts/39_build_hyp2000_double.sh` builds a second Hypoinverse, in double precision, to see which differences the original's precision makes.

3. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   For your own network, change `scripts/case.py` first. A small run: `DRAWS=2 bash scripts/run_all.sh`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
