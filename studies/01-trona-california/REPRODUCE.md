# Reproducing Trona: two years of seismicity

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/01-trona-california/. The raw data (about 830 MB) is not included: `data/SOURCE.md` lists every query and the terms of each source.

The study ran on seis 0.0.1 at two commits: HypoDD's steps (`scripts/09_hypodd_ct.py`, `25_hypodd.py` and `45_oracle_hypodd.py`) at b33a21750ea704073f90390221c3ef1b10f1fb5c, which repairs seis's HypoDD, and everything else at 7b33ba50f331f06ae796c0f90014bcf1226708f7. seis renamed functions between the two, so use these commits, each in its own environment.

1. Make a Python 3.14 environment with the versions in `environment.json` (installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@7b33ba50f331f06ae796c0f90014bcf1226708f7" \
       obspy==1.5.2 matplotlib==3.11.2
   ```

   The source-parameter oracle calls SourceSpec 1.8's functions directly, stage by stage on seis's output, so SourceSpec goes into the same environment without its dependencies (they are there already; SourceSpec 1.8 imports `scipy.integrate.cumtrapz`, which SciPy 1.14 removed, and the oracle script supplies `cumulative_trapezoid` in its place, as seis's oracle tests do):

   ```bash
   pip install --no-deps sourcespec==1.8 six
   ```

   HypoDD's steps need the second environment, with the same versions of the other packages:

   ```bash
   python3.14 -m venv .venv-hypodd
   .venv-hypodd/bin/pip install "seis[io] @ git+https://github.com/seisbrain/seis@b33a21750ea704073f90390221c3ef1b10f1fb5c" \
       obspy==1.5.2 matplotlib==3.11.2
   export PYTHON_HYPODD="$PWD/.venv-hypodd/bin/python"
   ```

2. Build the original programs the study compares seis with, its oracles: Hypoinverse's `hyp2000`, NonLinLoc's `Vel2Grid`, `Grid2Time` and `NLLoc`, GrowClust, `ph2dt` and `hypoDD` of HypoDD 2.1b, and HASH v1.2 (`hash_seis`). They are built from the seis sources at commit 7b33ba5. seis vendors NonLinLoc unmodified, Hypoinverse with only its line endings changed and GrowClust with one change (its algorithm parameters read from an optional namelist; this study gives none, so the compiled defaults apply). It does not vendor HypoDD, which carries no licence: its `scripts/build_reference.sh` downloads the source from its upstream repository (commit fb40407) and compiles it for local use only, changing nothing in the source but its array dimensions. Do not redistribute the binaries. seis's HypoDD is a clean-room implementation, and these scripts only run the binaries. The same script also downloads and builds programs that this study does not use. The build output is kept out of view, since compiler messages quote source lines (this needs CMake, Ninja, gfortran, perl and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin 7b33ba50f331f06ae796c0f90014bcf1226708f7
   git -C seis-src checkout 7b33ba50f331f06ae796c0f90014bcf1226708f7
   SEIS_HYPODD=ON bash seis-src/scripts/build_reference.sh > /dev/null 2>&1 || echo "the reference build failed"
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin" SEIS_SOURCE="$PWD/seis-src"
   ```

   `scripts/run_all.sh` builds two more programs from `SEIS_SOURCE` into `build/`, experiments, not oracles, that test explanations of the differences:

   - `scripts/39_build_hyp2000_double.sh`: hyp2000 with every real in double precision (`-freal-4-real-8`) and its angle constants in full;
   - `scripts/47_build_growclust_f64.sh`: GrowClust the same way (`-fdefault-real-8 -fdefault-double-8`, with the two edits seis's own double-precision test build makes).

   `HYPODD_F64_BIN_DIR` names a hypoDD with every real in double precision, built with the same two compiler flags (its source is not read or changed; keep the build output out of view, since compiler messages quote source lines):

   ```bash
   cmake -S seis-src -B hypodd-f64 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEIS_HYPODD=ON \
     -DSEIS_HASH=OFF -DSEIS_HYPOINVERSE=OFF -DSEIS_NONLINLOC=OFF -DSEIS_GROWCLUST=OFF -DSEIS_CPS=OFF \
     -DCMAKE_Fortran_FLAGS="-fdefault-real-8 -fdefault-double-8" \
     -DFETCHCONTENT_SOURCE_DIR_HYPODD_UPSTREAM="$PWD/seis-src/build/reference/cmake/_deps/hypodd_upstream-src" > /dev/null 2>&1
   cmake --build hypodd-f64 --target hypoDD > /dev/null 2>&1
   export HYPODD_F64_BIN_DIR="$PWD/hypodd-f64/cmake/hypodd"
   ```

3. Run everything from this folder. It first fetches the catalogs, station metadata, faults and ruptures into `data/` (`scripts/00_fetch_data.sh`, the queries in `data/SOURCE.md`) and then the waveforms (`scripts/02b_download_waveforms.sh`); both skip files they already have. The services return what they hold today, so a few later-reviewed events can differ:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`. Its last steps draw the figures (`scripts/24_figures.py`), run the oracles (`scripts/40_` to `49_`), each of which first checks that its copy of the seis step reproduces what the run wrote (they stop with a message if the variables above are not set), and delete the large working tables in `results/` (`scripts/26_cleanup.py`; `KEEP_TABLES=1` keeps them). With the data already in `data/`, `OFFLINE=1 bash scripts/run_all.sh` skips the downloads. The GrowClust bootstrap takes the longest of the study's own steps, about half an hour. The oracles take longer than the study, about two hours, half of it for the original GrowClust.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
