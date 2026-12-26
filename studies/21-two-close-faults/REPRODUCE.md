# Reproducing "Synthetic: two close faults, relocated"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/21-two-close-faults/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" \
       obspy==1.5.2 numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 pyarrow==27.0.0 matplotlib==3.11.2 ttcrpy==1.6.0 pyproj==3.8.0
   ```

2. Build the original programs the study compares seis with, GrowClust and `hypoDD` of HypoDD 2.1b, from the seis sources at the same commit. seis vendors GrowClust. It does not vendor HypoDD, which carries no licence: the script downloads its source from the upstream repository and compiles it for local use only. Do not redistribute the binaries. The build output is kept out of view, since compiler messages quote source lines (this needs CMake, Ninja, make, curl, sha256sum, gfortran, perl and a C compiler). The first `cmake` line switches off the programs this study does not need, and seis's script keeps that; the script also downloads the example data of REAL (4.7 MB), which it has no switch for. If a command fails, the rest of the block does not run and its variables stay unset, at which `scripts/run_all.sh` stops:

   ```bash
   git clone https://github.com/seisbrain/seis seis-src &&
   git -C seis-src fetch -q origin e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c &&
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c &&
   cmake -S seis-src -B seis-src/build/reference/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DSEIS_HASH=OFF -DSEIS_HYPOINVERSE=OFF -DSEIS_NONLINLOC=OFF -DSEIS_CPS=OFF -DSEIS_REAL=OFF > /dev/null 2>&1 &&
   SEIS_HYPODD=ON SEIS_QSEIS=OFF SEIS_ISOLA=OFF SEIS_CLUSTER2000=OFF SEIS_VELEST=OFF SEIS_SPECFEM2D=OFF \
     bash seis-src/scripts/build_reference.sh > /dev/null 2>&1 &&
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin" SEIS_SOURCE="$PWD/seis-src"
   ```

   `scripts/run_all.sh` also builds GrowClust in double precision from `SEIS_SOURCE`.

   The comparison also needs hypoDD in double precision, an experiment and not the oracle: the same downloaded source with two compiler flags. Its source is not read or changed; keep this output out of view too.

   ```bash
   cmake -S seis-src -B hypodd-f64 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEIS_HYPODD=ON \
     -DSEIS_HASH=OFF -DSEIS_HYPOINVERSE=OFF -DSEIS_NONLINLOC=OFF -DSEIS_GROWCLUST=OFF -DSEIS_CPS=OFF -DSEIS_REAL=OFF \
     -DCMAKE_Fortran_FLAGS="-fdefault-real-8 -fdefault-double-8" \
     -DFETCHCONTENT_SOURCE_DIR_HYPODD_UPSTREAM="$PWD/seis-src/build/reference/cmake/_deps/hypodd_upstream-src" > /dev/null 2>&1 &&
   cmake --build hypodd-f64 --target hypoDD > /dev/null 2>&1 &&
   export HYPODD_F64_BIN_DIR="$PWD/hypodd-f64/cmake/hypodd"
   ```

3. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   For your own network, change `scripts/case.py` first. A small run: `EVENTS=15 DRAWS=2 bash scripts/run_all.sh`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
