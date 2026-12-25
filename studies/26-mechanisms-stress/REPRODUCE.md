# Reproducing "Synthetic: focal mechanisms, then the stress"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/26-mechanisms-stress/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" matplotlib pyproj scipy
   ```

2. Build the original programs, hspec96 for the records and HASH and ISOLA for the comparison, from the seis sources at the same commit (this needs CMake, Ninja, make, gfortran and a C compiler; ISOLA's sources are downloaded from Zenodo, and the script also fetches example data of another program, REAL):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   SEIS_HYPODD=OFF SEIS_CLUSTER2000=OFF SEIS_VELEST=OFF SEIS_SPECFEM2D=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. pySATSI needs numpy below 2, so it gets an environment of its own:

   ```bash
   python3.12 -m venv pysatsi-env
   pysatsi-env/bin/pip install pysatsi==0.2.6
   export SEIS_PYSATSI_PYTHON="$PWD/pysatsi-env/bin/python"
   ```

4. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   For another case, change `scripts/case.py` first. A small run: `DRAWS=1 bash scripts/run_all.sh`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
