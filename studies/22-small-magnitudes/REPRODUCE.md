# Reproducing "Synthetic: magnitudes and stress drops of small earthquakes"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/22-small-magnitudes/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" matplotlib pyproj
   pip install --no-deps sourcespec==1.8 six
   ```

2. Build the original programs whose hspec96 makes the seismograms, from the seis sources at the same commit, which vendor them (this needs CMake, Ninja, gfortran and a C compiler):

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

   For your own network, change `scripts/case.py` first. A small run: `DRAWS=1 bash scripts/run_all.sh`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
