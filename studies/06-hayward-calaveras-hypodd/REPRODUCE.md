# Reproducing Hayward and Calaveras: HypoDD examples

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/06-hayward-calaveras-hypodd/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit bbe14a08591c0b98bf95f18a02dc7ee951f35109; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@bbe14a08591c0b98bf95f18a02dc7ee951f35109" matplotlib
   ```

2. Build the original programs the study compares seis with, its oracles: `ph2dt` and `hypoDD` of HypoDD 2.1b. seis does not vendor HypoDD, which carries no licence: its `scripts/build_reference.sh` downloads the source from its upstream repository (commit fb40407) and compiles it for local use only; the build changes nothing in the source but its array dimensions (seis's `vendor/README.md`, "Modifications": `cmake/hypodd` only resizes array-dimension parameters). Do not redistribute the binaries. seis's HypoDD is a clean-room implementation, and these scripts only run the binaries. The build output is kept out of view, since compiler messages quote source lines (this needs CMake, Ninja, gfortran and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin bbe14a08591c0b98bf95f18a02dc7ee951f35109
   git -C seis-src checkout bbe14a08591c0b98bf95f18a02dc7ee951f35109
   SEIS_HYPODD=ON bash seis-src/scripts/build_reference.sh > /dev/null 2>&1 || echo "the reference build failed"
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

   That build is optimised (`-O3`). To check that the results do not depend on it, the oracle scripts also run an unoptimised build (`-O0`) when `HYPODD_O0_BIN_DIR` names one, made from the same downloaded source (keep the build output out of view, since compiler messages quote source lines). The committed results include that check, so `CHECK_COMMITTED=1` needs it:

   ```bash
   cmake -S seis-src -B hypodd-O0 -G Ninja -DCMAKE_BUILD_TYPE=Debug -DSEIS_HYPODD=ON \
     -DSEIS_HASH=OFF -DSEIS_HYPOINVERSE=OFF -DSEIS_NONLINLOC=OFF -DSEIS_GROWCLUST=OFF -DSEIS_CPS=OFF \
     -DFETCHCONTENT_SOURCE_DIR_HYPODD_UPSTREAM="$PWD/seis-src/build/reference/cmake/_deps/hypodd_upstream-src" > /dev/null 2>&1
   cmake --build hypodd-O0 --target hypoDD ph2dt > /dev/null 2>&1
   export HYPODD_O0_BIN_DIR="$PWD/hypodd-O0/cmake/hypodd"
   ```

   An experiment for study 12, also in the committed results: `HYPODD_F64_BIN_DIR` names a build of hypoDD with two compiler flags added, `-fdefault-real-8 -fdefault-double-8`, which the oracle script runs for one iteration of each example (its source is not read or changed; keep the build output out of view):

   ```bash
   cmake -S seis-src -B hypodd-f64 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEIS_HYPODD=ON \
     -DSEIS_HASH=OFF -DSEIS_HYPOINVERSE=OFF -DSEIS_NONLINLOC=OFF -DSEIS_GROWCLUST=OFF -DSEIS_CPS=OFF \
     -DCMAKE_Fortran_FLAGS="-fdefault-real-8 -fdefault-double-8" \
     -DFETCHCONTENT_SOURCE_DIR_HYPODD_UPSTREAM="$PWD/seis-src/build/reference/cmake/_deps/hypodd_upstream-src" > /dev/null 2>&1
   cmake --build hypodd-f64 --target hypoDD > /dev/null 2>&1
   export HYPODD_F64_BIN_DIR="$PWD/hypodd-f64/cmake/hypodd"
   ```

3. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`; the oracle steps stop with a message if `SEIS_BIN_DIR` is not set.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
