# Reproducing Crandall Canyon: location

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/09-crandall-canyon-location/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" "obsplus==0.3.5" matplotlib
   ```

2. Build the original programs the study compares seis with, its oracles: Hypoinverse's `hyp2000` and NonLinLoc's `Vel2Grid`, `Grid2Time` and `NLLoc`. They are built from the seis sources at the same commit, which vendor NonLinLoc unmodified and Hypoinverse with only its line endings changed (this needs CMake, Ninja, gfortran and a C compiler; HypoDD is not needed here):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

   That build is optimised (`-O3`). To check that Hypoinverse's results do not depend on it, the oracle script also runs an unoptimised `hyp2000` (`-O0`) when `HYPOINVERSE_O0_BIN_DIR` names its folder. The committed results include that check, so `CHECK_COMMITTED=1` needs it:

   ```bash
   cmake -S seis-src -B hyp-O0 -G Ninja -DCMAKE_BUILD_TYPE=Debug -DSEIS_HYPOINVERSE=ON \
     -DSEIS_HASH=OFF -DSEIS_NONLINLOC=OFF -DSEIS_GROWCLUST=OFF -DSEIS_CPS=OFF -DSEIS_HYPODD=OFF
   cmake --build hyp-O0 --target hyp2000
   export HYPOINVERSE_O0_BIN_DIR="$PWD/hyp-O0/vendor/hypoinverse"
   ```

3. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   The whole run took 1 minute on a machine with 16 logical CPUs. It writes `results/`, `fig/` and a new `environment.json`; the oracle steps stop with a message if `SEIS_BIN_DIR` is not set.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
