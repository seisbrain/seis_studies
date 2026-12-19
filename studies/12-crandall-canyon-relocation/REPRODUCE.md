# Reproducing Crandall Canyon: relocation

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/12-crandall-canyon-relocation/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit bbe14a08591c0b98bf95f18a02dc7ee951f35109; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@bbe14a08591c0b98bf95f18a02dc7ee951f35109" "obsplus==0.3.5" matplotlib
   ```

2. Build the original programs the study compares seis with, its oracles: GrowClust, and `ph2dt` and `hypoDD` of HypoDD 2.1b. They are built from the seis sources at the same commit. seis vendors GrowClust with one change, its algorithm parameters read from an optional namelist instead of compiled in; it does not vendor HypoDD, which carries no licence: its `scripts/build_reference.sh` downloads the source from its upstream repository (commit fb40407) and compiles it for local use only; the build changes nothing in the source but its array dimensions (seis's `vendor/README.md`, "Modifications": `cmake/hypodd` only resizes array-dimension parameters). Do not redistribute the binaries. seis's HypoDD is a clean-room implementation, and these scripts only run the binaries. The build output is kept out of view, since compiler messages quote source lines (this needs CMake, Ninja, gfortran and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin bbe14a08591c0b98bf95f18a02dc7ee951f35109
   git -C seis-src checkout bbe14a08591c0b98bf95f18a02dc7ee951f35109
   SEIS_HYPODD=ON bash seis-src/scripts/build_reference.sh > /dev/null 2>&1 || echo "the reference build failed"
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

   To compare with the unmodified GrowClust as well, download its source at the commit seis vendors; the oracle script then compiles it (gfortran `-O3`, and `-O0`) once for each parameter set, written into `grow_params.f90` as upstream intends. The committed results include that comparison, so `CHECK_COMMITTED=1` needs it:

   ```bash
   mkdir growclust-upstream
   for f in grow_params.f90 input_subs.f90 vel_subs.f90 stats_subs.f90 growclust.f90; do
     curl -sSfL -o "growclust-upstream/$f" \
       "https://raw.githubusercontent.com/dttrugman/GrowClust/53226cf7662ab5bab5db87138d1ae63227d4ba63/SRC/$f"
   done
   export GROWCLUST_UPSTREAM_SRC="$PWD/growclust-upstream"
   ```

   Three more builds test the explanations of the differences, and the committed results include all three. `SEIS_SOURCE` lets `run_all.sh` build GrowClust with every real in double precision from the seis checkout (`scripts/40_build_growclust_f64.sh`, an experiment, not the oracle). `HYPODD_O0_BIN_DIR` names an unoptimised (`-O0`) build of hypoDD from the same downloaded source, and `HYPODD_F64_BIN_DIR` one with every real in double precision, made with two compiler flags only (its source is not read or changed; keep the build output out of view, since compiler messages quote source lines):

   ```bash
   export SEIS_SOURCE="$PWD/seis-src"
   cmake -S seis-src -B hypodd-O0 -G Ninja -DCMAKE_BUILD_TYPE=Debug -DSEIS_HYPODD=ON \
     -DSEIS_HASH=OFF -DSEIS_HYPOINVERSE=OFF -DSEIS_NONLINLOC=OFF -DSEIS_GROWCLUST=OFF -DSEIS_CPS=OFF \
     -DFETCHCONTENT_SOURCE_DIR_HYPODD_UPSTREAM="$PWD/seis-src/build/reference/cmake/_deps/hypodd_upstream-src" > /dev/null 2>&1
   cmake --build hypodd-O0 --target hypoDD ph2dt > /dev/null 2>&1
   export HYPODD_O0_BIN_DIR="$PWD/hypodd-O0/cmake/hypodd"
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

   For the original GrowClust, the oracle script writes the differential times and correlation coefficients of `xcordata.txt` with `%.17g`, as seis uses them, where seis's reference wrapper at this commit prints them with `%.5f` and `%.4f`. It does so through an in-memory copy of `seis.test.reference.growclust.core.write_inputs` with those two formats changed, and it asserts that the wrapper is bbe14a0's. The printed input is run as a separate experiment. seis's PR #55 ("GrowClust reference wrapper: write its inputs in full") makes the patch unnecessary for later seis versions.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
