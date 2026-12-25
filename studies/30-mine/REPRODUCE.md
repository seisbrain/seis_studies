# Reproducing "Synthetic: a mine"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/30-mine/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" matplotlib pyproj
   ```

2. Build the original programs, SPECFEM2D, which makes the waves, and Hypoinverse and NonLinLoc, with which seis's are compared, from the seis sources at the same commit (this needs CMake, Ninja, gfortran and a C compiler, and downloads SPECFEM2D):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   The simulations took 11 hours of one core in all in one run and 19 in another, on a busier machine (`WORKERS` sets how many run at a time); the rest takes some 25 minutes on three cores, 8 of them for three simulations that are made again. These times were read off the runs and are in no results file. Simulations that are done are kept in `data/waves/`.

   **For your own mine** change `scripts/case.py` first, and empty `data/waves/` after every change of it: the script does not notice every change, and would go on with waves of the old mine.

**Which step ran on which commit.** All steps ran on the commit above, but for the 75 simulations of `scripts/02_simulate.py`. These were made on 9f98cb330c9e5a9d6d6b134098fea670797e4a64, a commit shortly before it, and kept. Between the two commits only files of Hypoinverse changed: its reading of input files, its tests and its documentation. `scripts/41_repeat.py` makes three simulations again on the commit above, in a temporary folder: "times below P panel" and "times away S solid" by the original SPECFEM2D, and "times below P panel, by seis". They are equal bit for bit to those kept (`results/repeated_simulations.csv`, with hashes). The other 72 were not repeated on it. Say with `WAVES_COMMIT=COMMIT` which seis made `data/waves/`, if it is not the one that is installed.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
