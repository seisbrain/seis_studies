# Reproducing Trona: two years of seismicity

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/01-trona-california/. The raw data (about 830 MB) is not included: `data/SOURCE.md` lists every query and the terms of each source.

The study ran on seis 0.1.0 at commit bbe14a08591c0b98bf95f18a02dc7ee951f35109. Later versions of seis renamed some of the functions these scripts call, so use that commit.

1. Make a Python 3.14 environment with the versions in `environment.json` (installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@bbe14a08591c0b98bf95f18a02dc7ee951f35109" \
       obsplus==0.3.5 obspy==1.5.2 matplotlib==3.11.2
   ```

   The source-parameter oracle calls SourceSpec 1.8's functions directly, stage by stage on seis's output, so SourceSpec goes into the same environment without its dependencies (they are there already; SourceSpec 1.8 imports `scipy.integrate.cumtrapz`, which SciPy 1.14 removed, and the oracle script supplies `cumulative_trapezoid` in its place, as seis's oracle tests do):

   ```bash
   pip install --no-deps sourcespec==1.8 six
   ```

2. Build the original programs the study compares seis with, its oracles: Hypoinverse's `hyp2000`, NonLinLoc's `Vel2Grid`, `Grid2Time` and `NLLoc`, GrowClust, and `hypoDD` of HypoDD 2.1b. They are built from the seis sources at the same commit. seis vendors NonLinLoc unmodified, Hypoinverse with only its line endings changed and GrowClust with one change (its algorithm parameters read from an optional namelist; this study gives none, so the compiled defaults apply). It does not vendor HypoDD, which carries no licence: its `scripts/build_reference.sh` downloads the source from its upstream repository (commit fb40407) and compiles it for local use only, changing nothing in the source but its array dimensions. Do not redistribute the binaries. seis's HypoDD is a clean-room implementation, and these scripts only run the binaries. The build output is kept out of view, since compiler messages quote source lines (this needs CMake, Ninja, gfortran, perl and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin bbe14a08591c0b98bf95f18a02dc7ee951f35109
   git -C seis-src checkout bbe14a08591c0b98bf95f18a02dc7ee951f35109
   SEIS_HYPODD=ON bash seis-src/scripts/build_reference.sh > /dev/null 2>&1 || echo "the reference build failed"
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin" SEIS_SOURCE="$PWD/seis-src"
   ```

   `scripts/run_all.sh` builds three more programs from `SEIS_SOURCE` into `build/`:

   - `scripts/43_build_hash.sh`: the HASH oracle, `hash_seis` (seis's driver around HASH v1.2's unchanged subroutines), with the flags of seis's build and two per-file flags that seis#47 added after the study's commit, `-fno-automatic` for `fmamp_subs.f` and `-finit-integer=1` for `uncert_subs.f`: HASH reads two locals there before it sets them, and with the flags its output is the same at every optimisation level.
   - `scripts/39_build_hyp2000_double.sh` and `scripts/47_build_growclust_f64.sh`: experiments, not oracles, that test explanations of the differences: hyp2000 with every real in double precision (`-freal-4-real-8`) and GrowClust the same way (`-fdefault-real-8 -fdefault-double-8`, with the two edits seis's own double-precision test build makes).

   One more experiment needs a build of its own: `HYPODD_F64_BIN_DIR` names hypoDD built from the same downloaded source with every real in double precision, made with two compiler flags only (its source is not read or changed). The committed results include it:

   ```bash
   cmake -S seis-src -B hypodd-f64 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEIS_HYPODD=ON \
     -DSEIS_HASH=OFF -DSEIS_HYPOINVERSE=OFF -DSEIS_NONLINLOC=OFF -DSEIS_GROWCLUST=OFF -DSEIS_CPS=OFF \
     -DCMAKE_Fortran_FLAGS="-fdefault-real-8 -fdefault-double-8" \
     -DFETCHCONTENT_SOURCE_DIR_HYPODD_UPSTREAM="$PWD/seis-src/build/reference/cmake/_deps/hypodd_upstream-src" > /dev/null 2>&1
   cmake --build hypodd-f64 --target hypoDD > /dev/null 2>&1
   export HYPODD_F64_BIN_DIR="$PWD/hypodd-f64/cmake/hypodd"
   ```

   The relocation oracle writes GrowClust's input files in full (`%.17g`: positions, elevations, velocity model, differential times and coefficients), through an in-memory copy of the reference wrapper's writer with its formats changed: at the study's commit the wrapper rounds them (seis#55 writes them in full since).

3. Run everything from this folder. It first fetches the catalogs, station metadata, faults and ruptures into `data/` (`scripts/00_fetch_data.sh`, the queries in `data/SOURCE.md`) and then the waveforms (`scripts/02b_download_waveforms.sh`); both skip files they already have. The services return what they hold today, so a few later-reviewed events can differ:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`. Its last steps draw the figures (`scripts/24_figures.py`), run the bug reproductions in `scripts/repro/` and the comparison with the first run (`scripts/25_acceptance.py`), run the oracles (`scripts/40_` to `49_`), each of which first checks that its copy of the seis step reproduces what the run wrote (they stop with a message if the variables above are not set), and delete the large working tables in `results/` (`scripts/26_cleanup.py`; `KEEP_TABLES=1` keeps them). With the data already in `data/`, `OFFLINE=1 bash scripts/run_all.sh` skips the downloads. The GrowClust bootstrap takes the longest of the study's own steps, about half an hour. The oracles take longer than the study, about two hours, half of it for the original GrowClust.

   One experiment is not part of `run_all.sh`, since it needs a second seis: `python -I scripts/checks/hypodd_seis62.py SEIS_SRC` relocates the same inputs with seis#62 (commit 3f1b2520, its extension built in place in `SEIS_SRC`). Run it after the study with `KEEP_TABLES=1`. It writes `results/oracle_hypodd_seis62.json`.

   `results/changes.csv` compares field by field with the first run. To recompute it, copy that run's `results/` folder (this study's `results/` at seis_studies commit `cc0e0e5`) to `previous/results/` first; without it the step leaves the comparison out. `results/acceptance.json` needs only the first run's headline numbers, which the script holds.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
